"""Automated Windows Chrome CDP collector and pixel-verified annotator for YouTube Desktop."""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
import websockets

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.annotation_geometry import ICON_PADDING, MIN_TRACK_HEIGHT_RATIO, POLICY_VERSION, TRACK_HEIGHT_RATIO, valid_box
from tools.annotation_quality import CLASSES, clean_annotations

CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)

DATA_ROOT = ROOT / "data" / "platform_specialist_yolo" / "youtube" / "desktop"
STATE_DIR = ROOT / "data" / "desktop_collector_state"
PROFILE_DIR = STATE_DIR / "chrome_profile"
DRAFTS_DIR = STATE_DIR / "drafts"
PREVIEWS_DIR = STATE_DIR / "previews"
STATE_FILE = STATE_DIR / "collector_state.json"
EXCLUDED_FILE = STATE_DIR / "excluded_records.jsonl"

VIEWPORTS = (
    (1280, 720),
    (1366, 768),
    (1440, 900),
    (1920, 1080),
)

FULL_QUOTAS = {
    "long_regular_normal_play": 20,
    "long_regular_normal_pause": 20,
    "long_regular_normal_faded": 10,
    "long_regular_fullscreen_play": 20,
    "long_regular_fullscreen_pause": 20,
    "long_regular_fullscreen_faded": 10,
    "long_ad_normal_skip": 12,
    "long_ad_normal_countdown": 3,
    "long_ad_fullscreen_skip": 12,
    "long_ad_fullscreen_countdown": 3,
    "shorts_normal_play": 26,
    "shorts_normal_pause": 26,
    "shorts_normal_faded": 13,
    "shorts_fullscreen_play": 26,
    "shorts_fullscreen_pause": 26,
    "shorts_fullscreen_faded": 13,
}

PILOT_QUOTAS = {
    "long_regular_normal_play": 1,
    "long_regular_normal_pause": 1,
    "long_regular_normal_faded": 1,
    "long_regular_fullscreen_play": 1,
    "long_regular_fullscreen_pause": 1,
    "long_regular_fullscreen_faded": 1,
    "shorts_normal_play": 1,
    "shorts_normal_pause": 1,
    "shorts_normal_faded": 1,
    "shorts_fullscreen_play": 1,
    "shorts_fullscreen_pause": 1,
    "shorts_fullscreen_faded": 1,
}

# Diverse English seed videos (science, animation, tutorials, vlogs, music, news, nature, coding)
SEED_LONG_QUERIES = [
    "blender open movie 4k",
    "nature documentary 4k ultra hd",
    "python tutorial full course",
    "official music video vevo",
    "tech review smartphone 2025",
    "space documentary nasa 4k",
    "cooking recipe pasta tutorial",
    "minecraft survival gameplay",
    "classical piano concert live",
    "chess championship analysis",
    "car review test drive",
    "football highlights champions league",
    "astronomy black hole explained",
    "guitar lesson acoustic",
    "productivity desk setup tour",
]

SEED_LONG_IDS = [
    "aqz-KE-bpKQ", "YE7VzlLtp-4", "LXb3EKWsInQ", "BHACKCNDMW8", "linlz7-Pnvw",
    "6v2L2UGZJAM", "jfKfPfyJRdk", "rfscVS0vtbw", "_uQrJ0TkZlc", "M7lc1UVf-VE",
    "kJQP7kiw5Fk", "JGwWNGJdvx8", "OPf0YbXqDm0", "fJ9rUzIMcZQ", "YQHsXMglC9A",
    "2Vv-BfVoq4g", "RgKAFK5djSk", "CevxZvSJLk8", "hT_nvWreIhg", "09R8_2nJtjg",
    "dQw4w9WgXcQ", "9bZkp7q19f0", "e-ORhEE9VVg", "nfWlot6h_JM", "uelHwf8o7_U",
    "SlPhMPnQ58k", "0KSOMA3QBU0", "pRpeEdMmmQ0", "LsoLEjrDogU", "7wtfhZwyrcc",
    "bo_efYhYU2A", "lp-EO5I60KA", "RUBvG-c6P5k", "RBumgq5yVrA", "fRh_vgS2dFE",
    "K4TOrB7at0Y", "EngW7tLk6R8", "ScMzIvxBSi4", "tgbNymZ7vqY", "jNQXAC9IVRw",
    "C0DPdy98e4c", "ysz5S6PUM-U", "iik25wqIuFo", "3JZ_D3ELwOQ", "hLQl3WQQoQ0",
    "rYEDA3JcQqw", "YqeW9_5kURI", "kXYiU_JCYtU", "eVTXPUF4Oz4", "8SbUC-UaAxE",
]


DOM_COLLECT_JS = r"""(() => {
    const W = window.innerWidth, H = window.innerHeight;
    const url = location.href;
    const isShorts = url.includes('/shorts');

    const isVis = (el, checkHit=false) => {
        if (!el) return null;
        let cur = el;
        while (cur && cur.nodeType === 1) {
            const st = getComputedStyle(cur);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.12) return null;
            cur = cur.parentElement;
        }
        const r = el.getBoundingClientRect();
        if (r.width < 2 || r.height < 2) return null;
        if (r.right <= 1 || r.bottom <= 1 || r.left >= W - 1 || r.top >= H - 1) return null;
        if (checkHit) {
            const cx = Math.min(W - 1, Math.max(0, (Math.max(0, r.left) + Math.min(W, r.right)) / 2));
            const cy = Math.min(H - 1, Math.max(0, (Math.max(0, r.top) + Math.min(H, r.bottom)) / 2));
            const hit = document.elementFromPoint(cx, cy);
            if (hit && !el.contains(hit) && !hit.contains(el)) {
                const ar = hit.closest('ytd-reel-video-renderer');
                const er = el.closest('ytd-reel-video-renderer');
                if (ar && er && ar !== er) return null;
            }
        }
        return r;
    };

    const rJson = (r) => ({
        left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height
    });

    const clampRect = (r) => {
        const left = Math.max(0, r.left);
        const top = Math.max(0, r.top);
        const right = Math.min(W, r.right);
        const bottom = Math.min(H, r.bottom);
        if (right - left < 2 || bottom - top < 2) return null;
        return {left, top, right, bottom, width: right - left, height: bottom - top};
    };

    const glyphRectFromBtn = (btn) => {
        // Prefer union of actual rendered SVG vector primitives (excludes outer hover/pill circle!)
        const svg = btn.querySelector('svg');
        if (svg && isVis(svg)) {
            const prims = Array.from(svg.querySelectorAll('path, rect, circle, polygon, polyline, line'));
            const rects = [];
            for (const p of prims) {
                const st = getComputedStyle(p);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.05) continue;
                const pr = p.getBoundingClientRect();
                if (pr.width >= 1 && pr.height >= 1 && pr.right > 0 && pr.bottom > 0 && pr.left < W && pr.top < H) {
                    rects.push(pr);
                }
            }
            if (rects.length) {
                const u = {
                    left: Math.min(...rects.map(x => x.left)),
                    top: Math.min(...rects.map(x => x.top)),
                    right: Math.max(...rects.map(x => x.right)),
                    bottom: Math.max(...rects.map(x => x.bottom)),
                };
                u.width = u.right - u.left;
                u.height = u.bottom - u.top;
                const sr = svg.getBoundingClientRect();
                // Sanity check: primitive union shouldn't collapse to a line for square icons or exceed svg wildly
                if (u.width >= 3 && u.height >= 3) {
                    return clampRect(u) || clampRect(sr);
                }
                return clampRect(sr);
            }
            return clampRect(svg.getBoundingClientRect());
        }
        const img = btn.querySelector('img');
        if (img && isVis(img)) return clampRect(img.getBoundingClientRect());
        return clampRect(btn.getBoundingClientRect());
    };

    const mp = isShorts
        ? (document.querySelector('ytd-shorts') || document.body)
        : document.querySelector('#movie_player');

    // Find active playing/paused video visible inside viewport
    let v = null;
    if (isShorts) {
        const vids = Array.from(document.querySelectorAll('ytd-shorts video, video'));
        v = vids.find(x => {
            const r = x.getBoundingClientRect();
            return r.width > 100 && r.bottom > H * 0.2 && r.top < H * 0.8;
        }) || document.querySelector('video');
    } else {
        v = (mp && mp.querySelector('video')) || document.querySelector('video');
    }

    const dark = document.documentElement.hasAttribute('dark');
    const fsEl = document.fullscreenElement ? (document.fullscreenElement.id || document.fullscreenElement.tagName) : null;
    const isAd = !isShorts && !!(mp && (mp.classList.contains('ad-showing') || mp.classList.contains('ad-interrupting')));
    const controlsAutohide = !isShorts && !!(mp && mp.classList.contains('ytp-autohide'));

    const candidates = [];
    const unmapped = [];
    const seenKeys = new Set();

    const pushCand = (item) => {
        if (!item.svg_rect || !item.interaction_rect) return;
        const key = `${item.cls}:${Math.round(item.svg_rect.left/4)}:${Math.round(item.svg_rect.top/4)}`;
        if (seenKeys.has(key)) return;
        seenKeys.add(key);
        candidates.push(item);
    };

    if (!isShorts && mp) {
        // 1. Center bezel feedback
        const bz = mp.querySelector('.ytp-bezel');
        if (bz) {
            const st = getComputedStyle(bz);
            const r = bz.getBoundingClientRect();
            const svg = bz.querySelector('.ytp-bezel-icon svg');
            if (st.display !== 'none' && parseFloat(st.opacity) > 0.15 && r.width > 16) {
                const aria = (bz.getAttribute('aria-label') || '').toLowerCase();
                let cls = aria.includes('pause') ? 'pause' : (aria.includes('play') ? 'play' : null);
                if (!cls) {
                    const paths = bz.querySelectorAll('path');
                    const d = Array.from(paths).map(x => x.getAttribute('d') || '').join(' ');
                    cls = ((d.match(/\bM\b/gi) || []).length >= 2) ? 'pause' : 'play';
                }
                const gRect = glyphRectFromBtn(bz) || (svg ? clampRect(svg.getBoundingClientRect()) : clampRect(r));
                pushCand({
                    cls, role: 'center_feedback', policy: 'icon_only',
                    svg_rect: gRect, bezel_rect: clampRect(r), interaction_rect: clampRect(r),
                    label: bz.getAttribute('aria-label') || cls, id: 'ytp-bezel'
                });
            }
        }

        // 2. Bottom player chrome (when not faded)
        const chromeBottom = mp.querySelector('.ytp-chrome-bottom');
        const chromeVis = chromeBottom && parseFloat(getComputedStyle(chromeBottom).opacity) > 0.15 && !controlsAutohide;
        if (chromeVis) {
            const getLabel = (el) => (
                el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('data-title-no-tooltip') || ''
            ).trim();
            const addBtn = (sel, clsOrFn, policy='icon_only') => {
                const els = Array.from(mp.querySelectorAll(sel));
                const el = els.find(e => {
                    if (!isVis(e, policy !== 'visible_toggle' && policy !== 'text_readout')) return false;
                    if (typeof clsOrFn === 'function') return !!clsOrFn(e, getLabel(e));
                    return true;
                });
                const r = el ? isVis(el) : null;
                if (!r) return;
                const aria = getLabel(el);
                const cls = typeof clsOrFn === 'function' ? clsOrFn(el, aria) : clsOrFn;
                if (!cls) return;
                const sr = (policy === 'icon_only') ? glyphRectFromBtn(el) : clampRect(r);
                pushCand({
                    cls, role: (cls === 'play' || cls === 'pause') ? 'toolbar_control' : 'player_control',
                    policy, svg_rect: sr, interaction_rect: clampRect(r), label: aria || cls, id: sel
                });
            };
            addBtn('.ytp-prev-button', 'previous');
            addBtn('.ytp-play-button', (el, aria) => /pause/i.test(aria) ? 'pause' : (/play|replay/i.test(aria) ? 'play' : null));
            addBtn('.ytp-next-button', 'next');
            addBtn('.ytp-volume-icon, .ytp-mute-button, .ytp-volume-area button', (el, aria) => {
                if (/unmute/i.test(aria)) return 'volume_muted';
                if (/mute/i.test(aria)) return 'volume_on';
                // Fallback via SVG volume path data (muted contains a slash/x line)
                const d = Array.from(el.querySelectorAll('svg path')).map(p => p.getAttribute('d') || '').join(' ');
                if (d.length > 10) {
                    const volAttr = el.closest('.ytp-volume-area')?.querySelector('[aria-valuenow]')?.getAttribute('aria-valuenow');
                    if (volAttr === '0') return 'volume_muted';
                    return /M\s*31|L\s*31|m\s*-?\d/.test(d) ? 'volume_on' : 'volume_on';
                }
                return null;
            });
            addBtn('.ytp-time-contents, .ytp-time-display', 'time_display', 'text_readout');
            addBtn('.ytp-autonav-toggle-button, .ytp-autonav-toggle', 'autoplay', 'visible_toggle');
            addBtn('.ytp-subtitles-button', 'captions');
            addBtn('.ytp-settings-button', 'settings');
            addBtn('.ytp-miniplayer-button', 'minimize_player');
            addBtn('.ytp-remote-button', 'cast');
            addBtn('.ytp-fullscreen-button', (el, aria) => /exit/i.test(aria) ? 'exit_fullscreen' : 'fullscreen');
            const theater = mp.querySelector('.ytp-size-button');
            if (isVis(theater)) unmapped.push({name: 'theater_mode', label: theater.getAttribute('aria-label') || ''});

            const pb = mp.querySelector('.ytp-progress-bar');
            const pbr = isVis(pb);
            if (pbr && pbr.width > 30) {
                pushCand({
                    cls: isAd ? 'ad_progress_bar' : 'progress_bar',
                    role: 'seek_track', policy: 'visible_track',
                    svg_rect: clampRect(pbr), interaction_rect: clampRect(pbr), label: 'progress_bar', id: '.ytp-progress-bar'
                });
                const scrub = mp.querySelector('.ytp-scrubber-button');
                const sr = isVis(scrub);
                if (sr && sr.width >= 4 && !isAd) {
                    pushCand({
                        cls: 'playhead', role: 'seek_thumb', policy: 'visible_marker',
                        svg_rect: clampRect(sr), interaction_rect: clampRect(sr), label: 'playhead', id: '.ytp-scrubber-button'
                    });
                }
            }
        } else if (isAd) {
            const apb = mp.querySelector('.ytp-ad-persistent-progress-bar-container, .ytp-ad-progress-list');
            const apbr = isVis(apb);
            if (apbr && apbr.width > 30) {
                pushCand({
                    cls: 'ad_progress_bar', role: 'seek_track', policy: 'visible_track',
                    svg_rect: clampRect(apbr), interaction_rect: clampRect(apbr), label: 'ad_progress_bar', id: 'ad_persistent_bar'
                });
            }
        }

        // 3. Fullscreen in-player quick actions (like, dislike, comments, share, more_options)
        if (fsEl && !isAd && chromeVis) {
            mp.querySelectorAll('.ytp-fullscreen-quick-actions button, ytm-fullscreen-quick-actions button, yt-player-quick-actions-view-model button').forEach(b => {
                const r = isVis(b);
                if (!r || r.bottom > H - 2) return;
                const al = (b.getAttribute('aria-label') || '').toLowerCase();
                let cls = null;
                if (al.includes('like') && !al.includes('dislike')) cls = 'like';
                else if (al.includes('dislike')) cls = 'dislike';
                else if (al.includes('comment')) cls = 'comments';
                else if (al.startsWith('share')) cls = 'share';
                else if (al.includes('more action') || al.includes('more option')) cls = 'more_options';
                if (cls) {
                    pushCand({
                        cls, role: 'fullscreen_quick_action', policy: 'icon_only',
                        svg_rect: glyphRectFromBtn(b), interaction_rect: clampRect(r), label: al, id: 'fs_qa'
                    });
                }
            });
            const moreVids = mp.querySelector('.ytp-fullscreen-grid-expand-button, button[aria-label*="More videos"], .ytp-fullscreen-more-videos-button');
            if (isVis(moreVids)) {
                pushCand({
                    cls: 'more_videos', role: 'fullscreen_overlay', policy: 'icon_only',
                    svg_rect: glyphRectFromBtn(moreVids), interaction_rect: clampRect(moreVids.getBoundingClientRect()),
                    label: moreVids.getAttribute('aria-label') || 'more_videos', id: 'fs_more_videos'
                });
            }
        }

        // 4. Ad overlay controls inside player
        let skipState = 'none';
        let skipCountdownText = null;
        let advertiserName = null;
        if (isAd) {
            const cdEl = mp.querySelector('.ytp-ad-preview-container, .ytp-preview-ad__text');
            if (isVis(cdEl)) {
                skipCountdownText = (cdEl.innerText || '').trim();
                skipState = 'countdown';
            }
            const skipBtn = mp.querySelector('.ytp-skip-ad-button, .ytp-ad-skip-button, .ytp-ad-skip-button-modern');
            const skR = isVis(skipBtn);
            if (skR && skR.width > 20) {
                const txt = (skipBtn.innerText || '').trim();
                if (!/\bskip(?:\s+ads?)?\s+in\b/i.test(txt) && !/^\d+$/.test(txt)) {
                    skipState = 'available';
                    pushCand({
                        cls: 'skip_ad', role: 'ad_control', policy: 'text_and_icon',
                        svg_rect: clampRect(skR), interaction_rect: clampRect(skR), label: txt || 'Skip', id: 'skip_ad'
                    });
                }
            }
            const adInfo = mp.querySelector('.ytp-ad-info-dialog-button, .ytp-ad-button[aria-label*="Ad"], button[aria-label*="My Ad Center"]');
            if (isVis(adInfo)) {
                pushCand({cls: 'ad_info', role: 'ad_control', policy: 'icon_only', svg_rect: glyphRectFromBtn(adInfo), interaction_rect: clampRect(adInfo.getBoundingClientRect()), label: adInfo.getAttribute('aria-label')||'', id: 'ad_info'});
            }
            const visitAd = mp.querySelector('a.ytp-ad-visit-advertiser-link, button.ytp-visit-advertiser-link');
            if (isVis(visitAd)) {
                advertiserName = (visitAd.innerText || '').trim();
                pushCand({cls: 'visit_advertiser', role: 'ad_control', policy: 'text_button', svg_rect: clampRect(visitAd.getBoundingClientRect()), interaction_rect: clampRect(visitAd.getBoundingClientRect()), label: advertiserName, id: 'visit_advertiser'});
            }
            mp.querySelectorAll('.ytp-ad-player-overlay-layout button, .ytp-ad-player-overlay-layout a[role="button"], .ytp-ad-action-interstitial-action-button').forEach(el => {
                if (el === skipBtn || el === adInfo || el === visitAd) return;
                const r = isVis(el);
                if (!r) return;
                const txt = (el.innerText || el.getAttribute('aria-label') || '').trim();
                if (txt && r.width > 35 && r.height >= 24) {
                    pushCand({cls: 'ad_cta', role: 'ad_control', policy: 'visible_button', svg_rect: clampRect(r), interaction_rect: clampRect(r), label: txt, id: 'inplayer_ad_cta'});
                }
            });
            const brandEl = mp.querySelector('.ytp-ad-player-overlay-layout__ad-disclosure-container, .ytp-ad-simple-ad-badge, .ytp-ad-avatar-lockup-card');
            if (!advertiserName && brandEl) advertiserName = (brandEl.innerText || '').trim().split('\n')[0];
        }

        // 5. Normal watch below-player action row & right-panel active ad card
        if (!fsEl) {
            const meta = document.querySelector('#above-the-fold, ytd-watch-metadata');
            if (meta) {
                const av = meta.querySelector('#owner #avatar img, ytd-video-owner-renderer img#img');
                if (isVis(av, true)) pushCand({cls: 'channel', role: 'action_row', policy: 'artwork', svg_rect: clampRect(av.getBoundingClientRect()), interaction_rect: clampRect(av.getBoundingClientRect()), label: 'channel', id: 'watch_avatar'});
                const sub = meta.querySelector('#subscribe-button button, ytd-subscribe-button-renderer button');
                if (isVis(sub, true)) pushCand({cls: 'subscribe', role: 'action_row', policy: 'visible_button', svg_rect: clampRect(sub.getBoundingClientRect()), interaction_rect: clampRect(sub.getBoundingClientRect()), label: sub.innerText?.trim()||'Subscribe', id: 'watch_subscribe'});
                const likeB = meta.querySelector('like-button-view-model button, button[aria-label^="like this video"]');
                if (isVis(likeB, true)) pushCand({cls: 'like', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(likeB), interaction_rect: clampRect(likeB.getBoundingClientRect()), label: likeB.getAttribute('aria-label')||'Like', id: 'watch_like'});
                const disB = meta.querySelector('dislike-button-view-model button, button[aria-label^="Dislike this video"]');
                if (isVis(disB, true)) pushCand({cls: 'dislike', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(disB), interaction_rect: clampRect(disB.getBoundingClientRect()), label: disB.getAttribute('aria-label')||'Dislike', id: 'watch_dislike'});
                const shareB = meta.querySelector('#actions button[aria-label="Share"]');
                if (isVis(shareB, true)) pushCand({cls: 'share', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(shareB), interaction_rect: clampRect(shareB.getBoundingClientRect()), label: 'Share', id: 'watch_share'});
                const dlB = meta.querySelector('#actions ytd-download-button-renderer button, #actions button[aria-label="Download"]');
                if (isVis(dlB, true)) pushCand({cls: 'download', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(dlB), interaction_rect: clampRect(dlB.getBoundingClientRect()), label: dlB.getAttribute('aria-label')||'Download', id: 'watch_download'});
                const saveB = meta.querySelector('#actions button[aria-label*="Save"]');
                if (isVis(saveB, true)) pushCand({cls: 'save', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(saveB), interaction_rect: clampRect(saveB.getBoundingClientRect()), label: 'Save', id: 'watch_save'});
                const askB = meta.querySelector('#actions button[aria-label="Ask"]');
                if (isVis(askB, true)) pushCand({cls: 'ask', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(askB), interaction_rect: clampRect(askB.getBoundingClientRect()), label: 'Ask', id: 'watch_ask'});
                const moreB = meta.querySelector('#actions button[aria-label="More actions"], #actions button[aria-label="More options"], #actions ytd-menu-renderer > yt-button-shape button, #actions ytd-menu-renderer > #button-shape button');
                if (isVis(moreB, true)) pushCand({cls: 'more_options', role: 'action_row', policy: 'icon_only', svg_rect: glyphRectFromBtn(moreB), interaction_rect: clampRect(moreB.getBoundingClientRect()), label: moreB.getAttribute('aria-label')||'More actions', id: 'watch_more'});
            }
            if (isAd) {
                document.querySelectorAll('#panels ytd-engagement-panel-section-list-renderer, #secondary ytd-in-feed-ad-layout-renderer, #secondary ytd-ad-slot-renderer, #secondary ytd-action-companion-ad-renderer, #secondary ytd-companion-slot-renderer').forEach(panel => {
                    if (!isVis(panel)) return;
                    const hdr = panel.querySelector('h2, #title, .yt-ad-badge-view-model, yt-formatted-string');
                    if (hdr && !advertiserName) advertiserName = (hdr.innerText || '').trim().split('\n')[0];
                    const m = panel.querySelector('button[aria-label*="More"], yt-icon-button button[aria-label*="menu"], button[aria-label="More actions"]');
                    if (isVis(m, true)) pushCand({cls: 'ad_more_options', role: 'ad_panel', policy: 'icon_only', svg_rect: glyphRectFromBtn(m), interaction_rect: clampRect(m.getBoundingClientRect()), label: m.getAttribute('aria-label')||'', id: 'ad_panel_more'});
                    const c = panel.querySelector('button[aria-label="Close"]');
                    if (isVis(c, true)) pushCand({cls: 'hide_content', role: 'ad_panel', policy: 'icon_only', svg_rect: glyphRectFromBtn(c), interaction_rect: clampRect(c.getBoundingClientRect()), label: 'Close', id: 'ad_panel_close'});
                    panel.querySelectorAll('a.yt-spec-button-shape-next, button.yt-spec-button-shape-next').forEach(cta => {
                        if (isVis(cta, true) && (cta.innerText||'').trim()) {
                            pushCand({cls: 'ad_cta', role: 'ad_panel', policy: 'visible_button', svg_rect: clampRect(cta.getBoundingClientRect()), interaction_rect: clampRect(cta.getBoundingClientRect()), label: cta.innerText.trim(), id: 'ad_panel_cta'});
                        }
                    });
                });
            }
        }
    } else if (isShorts) {
        // Center bezel on visible shorts player
        document.querySelectorAll('ytd-shorts .ytp-bezel').forEach(bz => {
            const st = getComputedStyle(bz);
            const r = bz.getBoundingClientRect();
            if (st.display === 'none' || parseFloat(st.opacity) < 0.15 || r.width < 16) return;
            if (r.top < 0 || r.bottom > H) return;
            const aria = (bz.getAttribute('aria-label') || '').toLowerCase();
            let cls = aria.includes('pause') ? 'pause' : (aria.includes('play') ? 'play' : null);
            if (!cls) {
                const paths = bz.querySelectorAll('path');
                const d = Array.from(paths).map(x => x.getAttribute('d') || '').join(' ');
                cls = ((d.match(/\bM\b/gi) || []).length >= 2) ? 'pause' : 'play';
            }
            pushCand({
                cls, role: 'center_feedback', policy: 'icon_only',
                svg_rect: glyphRectFromBtn(bz) || clampRect(r), bezel_rect: clampRect(r), interaction_rect: clampRect(r),
                label: aria || cls, id: 'shorts_bezel'
            });
        });

        // Visible buttons inside ytd-shorts (verify ancestor opacity & hit-test active reel)
        const activeReel = Array.from(document.querySelectorAll('ytd-reel-video-renderer')).find(el => {
            const r = el.getBoundingClientRect();
            return r.width > 100 && r.top < H * 0.5 && r.bottom > H * 0.5;
        }) || document.querySelector('ytd-reel-video-renderer[is-active]') || document.querySelector('ytd-shorts');
        document.querySelectorAll('ytd-shorts button, ytd-shorts [role="button"]').forEach(b => {
            const ownerReel = b.closest('ytd-reel-video-renderer');
            if (ownerReel && activeReel && ownerReel !== activeReel) return;
            const r = isVis(b, true);
            if (!r) return;
            const aria = (b.getAttribute('aria-label') || b.getAttribute('title') || '').trim();
            const al = aria.toLowerCase();
            if (!al) return;
            let cls = null, role = 'shorts_control', policy = 'icon_only';
            if (/^pause\b/.test(al)) { cls = 'pause'; role = 'toolbar_control'; }
            else if (/^play\b/.test(al)) { cls = 'play'; role = 'toolbar_control'; }
            else if (/^unmute\b/.test(al)) cls = 'volume_muted';
            else if (/^mute\b/.test(al)) cls = 'volume_on';
            else if ((/subtitles|captions/i.test(al)) && !/no captions|unavailable/i.test(al)) cls = 'captions';
            else if (al === 'more actions' || al === 'more options') cls = 'more_options';
            else if (/exit full screen/i.test(al)) cls = 'exit_fullscreen';
            else if (/enter full screen|full screen/i.test(al)) cls = 'fullscreen';
            else if (/^subscribe\b|^subscribed\b/i.test(al)) { cls = 'subscribe'; policy = 'visible_button'; }
            else if (/^go to channel/i.test(al)) { cls = 'channel'; policy = 'artwork'; }
            else if (/like this video|^like\b/i.test(al) && !al.includes('dislike')) cls = 'like';
            else if (/dislike this video|^dislike\b/i.test(al)) cls = 'dislike';
            else if (/comment/i.test(al)) cls = 'comments';
            else if (/^share\b/i.test(al)) cls = 'share';
            else if (/^remix\b/i.test(al)) cls = 'remix';
            else if (/previous video/i.test(al)) { cls = 'previous'; role = 'shorts_nav'; }
            else if (/next video/i.test(al)) { cls = 'next'; role = 'shorts_nav'; }
            else if (/sound/i.test(al)) { cls = 'sound'; policy = 'artwork'; }
            if (cls) {
                const useGlyph = (policy === 'icon_only' || cls === 'channel');
                pushCand({
                    cls, role, policy,
                    svg_rect: useGlyph ? glyphRectFromBtn(b) : clampRect(r),
                    interaction_rect: clampRect(r), label: aria, id: 'shorts_btn'
                });
            }
        });

        // Channel avatar & sound thumbnail in visible Shorts card
        document.querySelectorAll('ytd-shorts img#img, ytd-shorts yt-img-shadow img, ytd-shorts ytSpecAvatarShape img').forEach(img => {
            const ownerReel = img.closest('ytd-reel-video-renderer');
            if (ownerReel && activeReel && ownerReel !== activeReel) return;
            const r = isVis(img, true);
            if (!r || r.width < 20 || r.width > 80 || r.top < H * 0.45) return;
            const link = img.closest('a, [role="button"]');
            const al = (link?.getAttribute('aria-label') || img.alt || '').toLowerCase();
            if (al.includes('sound') || link?.getAttribute('href')?.includes('/source/') || r.left > W * 0.55) {
                pushCand({cls: 'sound', role: 'shorts_rail', policy: 'artwork', svg_rect: clampRect(r), interaction_rect: clampRect(r), label: 'sound', id: 'shorts_sound_art'});
            } else {
                pushCand({cls: 'channel', role: 'shorts_meta', policy: 'artwork', svg_rect: clampRect(r), interaction_rect: clampRect(r), label: 'channel', id: 'shorts_avatar'});
            }
        });

        // Progress bar at bottom of active visible Short card
        const spb = Array.from(document.querySelectorAll(
            'ytd-shorts yt-progress-bar-line, ytd-shorts .ytProgressBarLineHost, ytd-shorts .ytdReelVideoRendererScrubber, ytd-shorts #scrubber, ytd-shorts #progress-bar-line, ytd-shorts tp-yt-paper-progress, ytd-shorts .ytp-progress-bar'
        )).find(pb => {
            const ownerReel = pb.closest('ytd-reel-video-renderer');
            if (ownerReel && activeReel && ownerReel !== activeReel) return false;
            const r = isVis(pb);
            return r && r.width > 120 && r.top > H * 0.55 && r.bottom <= H;
        });
        if (spb) {
            const r = isVis(spb);
            pushCand({cls: 'progress_bar', role: 'seek_track', policy: 'visible_track', svg_rect: clampRect(r), interaction_rect: clampRect(r), label: 'progress_bar', id: 'shorts_pb'});
        }

        document.querySelectorAll('ytd-shorts .ytShortsSuggestedActionViewModelDynamicHostContainer').forEach(ch => {
            if (isVis(ch)) unmapped.push({name: 'suggested_search_chip', label: (ch.innerText || '').trim().slice(0, 40)});
        });
    }

    const vidMatch = url.match(/(?:watch\?v=|shorts\/)([A-Za-z0-9_-]{11})/);
    return {
        url,
        video_id: vidMatch ? vidMatch[1] : null,
        title: document.title,
        content_form: isShorts ? 'short_video' : 'full_video',
        theme: dark ? 'dark' : 'light',
        viewport: [W, H],
        dpr: window.devicePixelRatio || 1,
        fullscreen: !!fsEl,
        fullscreen_kind: fsEl ? 'player' : 'none',
        fullscreen_element: fsEl,
        is_ad: isAd,
        skip_state: isAd ? (candidates.some(c => c.cls === 'skip_ad') ? 'available' : 'countdown') : 'none',
        advertiser: typeof advertiserName !== 'undefined' ? advertiserName : null,
        controls_autohide: controlsAutohide,
        playback_state: v ? (v.paused ? 'paused' : 'playing') : 'unknown',
        muted: v ? !!v.muted : null,
        current_time: v ? v.currentTime : null,
        duration: v ? v.duration : null,
        candidates,
        unmapped
    };
})()"""


def find_chrome() -> str:
    for path in CHROME_CANDIDATES:
        if path.exists():
            return str(path)
    raise FileNotFoundError("Google Chrome executable not found")


def dhash(image: Image.Image, crop_center: bool = False) -> int:
    if crop_center:
        w, h = image.size
        image = image.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
    sample = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(sample[:, 1:] > sample[:, :-1]).tobytes(), "big")


def verify_center_bezel_pixels(rgb: np.ndarray, c: dict, img_w: int, img_h: int):
    """Verify center bezel glyph is genuinely visible in PNG pixels and use exact transformed SVG path bounds."""
    sr = c.get("svg_rect") or c["interaction_rect"]
    br = c.get("bezel_rect") or sr
    x1 = max(0, int(round(sr["left"])))
    y1 = max(0, int(round(sr["top"])))
    x2 = min(img_w, int(round(sr["right"])))
    y2 = min(img_h, int(round(sr["bottom"])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    bx1 = max(0, int(round(br["left"])))
    by1 = max(0, int(round(br["top"])))
    bx2 = min(img_w, int(round(br["right"])))
    by2 = min(img_h, int(round(br["bottom"])))
    b_gray = rgb[by1:by2, bx1:bx2].mean(axis=2) if (bx2 > bx1 and by2 > by1) else rgb[y1:y2, x1:x2].mean(axis=2)
    circle_bg = float(np.percentile(b_gray, 30))

    roi_gray = rgb[y1:y2, x1:x2].mean(axis=2)
    peak = float(np.percentile(roi_gray, 97))
    if peak - circle_bg < 28.0 or peak < 130.0:
        return None

    # Verify bright glyph pixels fill a meaningful portion of the SVG path box (not an already-faded ghost)
    fg_frac = float((roi_gray >= (circle_bg + max(24.0, (peak - circle_bg) * 0.42))).mean())
    if fg_frac < 0.14:
        return None

    # Use exact CSS-transformed SVG path bounds when bounded inside the circular bezel; clamp if oversized
    bw = max(1.0, br["width"])
    gx1, gy1, gx2, gy2 = x1, y1, x2, y2
    if (gx2 - gx1) > bw * 0.78 or (gy2 - gy1) > bw * 0.78:
        thr = circle_bg + (peak - circle_bg) * 0.50
        ys, xs = np.where(roi_gray >= thr)
        if len(xs) < 20:
            return None
        gx1, gy1, gx2, gy2 = x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1

    gw, gh = gx2 - gx1, gy2 - gy1
    px = max(3.0, round(gw * ICON_PADDING))
    py = max(3.0, round(gh * ICON_PADDING))
    box = [float(max(0, gx1 - px)), float(max(0, gy1 - py)), float(min(img_w, gx2 + px)), float(min(img_h, gy2 + py))]
    return box, [float(gx1), float(gy1), float(gx2), float(gy2)], round((peak - circle_bg) * min(1.0, fg_frac * 2.5), 1)


def tight_icon_from_svg_or_pixels(rgb: np.ndarray, c: dict, img_w: int, img_h: int):
    """Verify SVG path rect has real pixel contrast against its container, then pad by ~18%."""
    sr = c["svg_rect"]
    ir = c["interaction_rect"]
    x1 = max(0, int(round(sr["left"])))
    y1 = max(0, int(round(sr["top"])))
    x2 = min(img_w, int(round(sr["right"])))
    y2 = min(img_h, int(round(sr["bottom"])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    # Measure pixel contrast inside expanded box [ix1..ix2] or SVG bbox
    ix1 = max(0, int(round(ir["left"])))
    iy1 = max(0, int(round(ir["top"])))
    ix2 = min(img_w, int(round(ir["right"])))
    iy2 = min(img_h, int(round(ir["bottom"])))
    roi = rgb[y1:y2, x1:x2].astype(np.float32)
    outer = rgb[iy1:iy2, ix1:ix2].astype(np.float32) if (ix2 > ix1 and iy2 > iy1) else roi
    if outer.size == 0 or roi.size == 0:
        return None
    # Check visual existence: either distinct color range inside SVG or edge contrast against container
    spread = float(np.percentile(roi, 98) - np.percentile(roi, 2))
    outer_bg = np.median(outer.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(roi - outer_bg[None, None, :], axis=2)
    max_contrast = float(np.percentile(dist, 96))
    if spread < 18.0 and max_contrast < 18.0:
        return None  # Invisible / completely blended icon

    # Tighten to visible high-contrast core inside svg_rect if svg_rect has generous internal padding
    thr = max(16.0, max_contrast * 0.40)
    ys, xs = np.where(dist > thr)
    if len(xs) >= 6:
        gx1 = x1 + int(xs.min())
        gy1 = y1 + int(ys.min())
        gx2 = x1 + int(xs.max()) + 1
        gy2 = y1 + int(ys.max()) + 1
    else:
        gx1, gy1, gx2, gy2 = x1, y1, x2, y2
    gw = max(3, gx2 - gx1)
    gh = max(3, gy2 - gy1)
    px = max(2.0, round(gw * ICON_PADDING))
    py = max(2.0, round(gh * ICON_PADDING))
    box = [float(max(0, gx1 - px)), float(max(0, gy1 - py)), float(min(img_w, gx2 + px)), float(min(img_h, gy2 + py))]
    return box, [float(gx1), float(gy1), float(gx2), float(gy2)]


def build_pixel_verified_annotations(png_bytes: bytes, dom: dict):
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"))
        w, h = im.size
    anns = []
    min_track_h = max(3.0, round(h * TRACK_HEIGHT_RATIO))
    for c in dom.get("candidates", []):
        cls = c["cls"]
        if cls not in CLASSES:
            continue
        role = c["role"]
        pol = c["policy"]
        sr = c["svg_rect"]
        ir = c["interaction_rect"]
        inter_xyxy = [round(ir["left"], 1), round(ir["top"], 1), round(ir["right"], 1), round(ir["bottom"], 1)]

        if role == "center_feedback":
            res = verify_center_bezel_pixels(rgb, c, w, h)
            if res is None:
                continue
            box, vis_box, contrast = res
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "visible_content_xyxy": vis_box,
                "interaction_xyxy": inter_xyxy, "control_role": role, "geometry_policy": pol,
                "geometry_policy_version": POLICY_VERSION, "geometry_source": "dom_cdp_bezel_verified",
                "geometry_reviewed": True, "review_required": False, "source_label": c["label"],
                "visible_evidence": f"bezel_contrast={contrast}",
            })
        elif pol == "visible_track":
            x1 = max(0.0, round(sr["left"], 1))
            x2 = min(float(w), round(sr["right"], 1))
            if x2 - x1 < 25:
                continue
            # Check visible horizontal stripe contrast in PNG
            ty1 = max(0, int(round(sr["top"])) - 4)
            ty2 = min(h, int(round(sr["bottom"])) + 4)
            stripe = rgb[ty1:ty2, int(x1):int(x2)]
            if stripe.size == 0 or float(stripe.std()) < 4.0:
                continue
            cy = (sr["top"] + sr["bottom"]) / 2.0
            half_h = max(min_track_h / 2.0, (sr["bottom"] - sr["top"]) / 2.0)
            y1 = max(0.0, round(cy - half_h, 1))
            y2 = min(float(h), round(cy + half_h, 1))
            if y2 - y1 < min_track_h:
                if y1 <= 0.5:
                    y2 = min(float(h), round(min_track_h, 1))
                else:
                    y1 = max(0.0, round(y2 - min_track_h, 1))
            box = [x1, y1, x2, y2]
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "interaction_xyxy": inter_xyxy,
                "control_role": role, "geometry_policy": pol, "geometry_policy_version": POLICY_VERSION,
                "geometry_source": "dom_cdp_track_verified", "geometry_reviewed": True,
                "review_required": False, "source_label": c["label"],
            })
        elif pol == "visible_marker":  # playhead
            px1 = max(0, int(round(sr["left"])) - 2)
            py1 = max(0, int(round(sr["top"])) - 2)
            px2 = min(w, int(round(sr["right"])) + 2)
            py2 = min(h, int(round(sr["bottom"])) + 2)
            roi = rgb[py1:py2, px1:px2]
            if roi.size == 0:
                continue
            redness = roi[:, :, 0].astype(np.int16) - np.maximum(roi[:, :, 1], roi[:, :, 2]).astype(np.int16)
            if (redness > 45).sum() < 8 and roi.std() < 12.0:
                continue
            box = [max(0.0, round(sr["left"] - 2, 1)), max(0.0, round(sr["top"] - 2, 1)),
                   min(float(w), round(sr["right"] + 2, 1)), min(float(h), round(sr["bottom"] + 2, 1))]
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "interaction_xyxy": inter_xyxy,
                "control_role": role, "geometry_policy": pol, "geometry_policy_version": POLICY_VERSION,
                "geometry_source": "dom_cdp_playhead_verified", "geometry_reviewed": True,
                "review_required": False, "source_label": c["label"],
            })
        elif pol in {"visible_button", "text_and_icon", "text_button", "text_readout"}:
            box = [max(0.0, round(sr["left"], 1)), max(0.0, round(sr["top"], 1)),
                   min(float(w), round(sr["right"], 1)), min(float(h), round(sr["bottom"], 1))]
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            roi = rgb[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if roi.size == 0 or roi.std() < 6.0 or float(np.percentile(roi, 98) - np.percentile(roi, 2)) < 48.0:
                continue
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "interaction_xyxy": inter_xyxy,
                "control_role": role, "geometry_policy": pol, "geometry_policy_version": POLICY_VERSION,
                "geometry_source": "dom_cdp_button_verified", "geometry_reviewed": True,
                "review_required": False, "source_label": c["label"],
            })
        elif pol == "visible_toggle":  # autoplay
            box = [max(0.0, round(ir["left"] + 2, 1)), max(0.0, round(ir["top"] + 4, 1)),
                   min(float(w), round(ir["right"] - 2, 1)), min(float(h), round(ir["bottom"] - 4, 1))]
            roi = rgb[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if roi.size == 0 or roi.std() < 6.0:
                continue
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "interaction_xyxy": inter_xyxy,
                "control_role": role, "geometry_policy": pol, "geometry_policy_version": POLICY_VERSION,
                "geometry_source": "dom_cdp_toggle_verified", "geometry_reviewed": True,
                "review_required": False, "source_label": c["label"],
                "autoplay_state": "on" if "on" in c["label"].lower() else "off",
            })
        elif pol == "artwork":
            box = [max(0.0, round(sr["left"], 1)), max(0.0, round(sr["top"], 1)),
                   min(float(w), round(sr["right"], 1)), min(float(h), round(sr["bottom"], 1))]
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            roi = rgb[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if roi.size == 0 or float(np.percentile(roi, 98) - np.percentile(roi, 2)) < 35.0:
                continue
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "interaction_xyxy": inter_xyxy,
                "control_role": role, "geometry_policy": pol, "geometry_policy_version": POLICY_VERSION,
                "geometry_source": "dom_cdp_artwork", "geometry_reviewed": True,
                "review_required": False, "source_label": c["label"],
            })
        else:
            res = tight_icon_from_svg_or_pixels(rgb, c, w, h)
            if res is None:
                continue
            box, vis_box = res
            anns.append({
                "class": cls, "xyxy": box, "visual_xyxy": box, "visible_content_xyxy": vis_box,
                "interaction_xyxy": inter_xyxy, "control_role": role, "geometry_policy": pol,
                "geometry_policy_version": POLICY_VERSION, "geometry_source": "dom_cdp_icon_verified",
                "geometry_reviewed": True, "review_required": False, "source_label": c["label"],
            })

    # Ensure every playhead center falls inside a progress_bar
    tracks = [a["xyxy"] for a in anns if a["class"] == "progress_bar"]
    final_anns = []
    for a in anns:
        if a["class"] == "playhead":
            cx = (a["xyxy"][0] + a["xyxy"][2]) / 2.0
            cy = (a["xyxy"][1] + a["xyxy"][3]) / 2.0
            if not any(t[0] <= cx <= t[2] and t[1] <= cy <= t[3] for t in tracks):
                continue
        final_anns.append(a)
    clean_anns, _ = clean_annotations(final_anns, (w, h))
    return clean_anns, (w, h)


def draw_preview(png_bytes: bytes, anns: list, out_path: Path):
    with Image.open(io.BytesIO(png_bytes)) as im:
        img = im.convert("RGB")
    draw = ImageDraw.Draw(img)
    palette = {
        "play": (0, 230, 118), "pause": (255, 171, 0), "progress_bar": (255, 87, 34),
        "ad_progress_bar": (255, 214, 0), "playhead": (255, 235, 59), "volume_on": (0, 176, 255),
        "volume_muted": (255, 23, 68), "fullscreen": (213, 0, 249), "exit_fullscreen": (156, 39, 176),
        "skip_ad": (255, 64, 129), "subscribe": (255, 82, 82), "like": (76, 175, 80),
        "dislike": (244, 67, 54), "channel": (255, 193, 7),
    }
    placed_labels = []
    for a in anns:
        cls = a["class"]
        col = palette.get(cls, (100, 220, 255))
        x1, y1, x2, y2 = a["xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        tag = f"{cls}[CTR]" if a.get("control_role") == "center_feedback" else cls
        tw = len(tag) * 6 + 4
        # Smart label placement to avoid overlap
        candidates_y = [max(2, int(y1) - 14), min(img.height - 14, int(y2) + 2), max(2, int(y1) - 26), min(img.height - 14, int(y2) + 14)]
        lx = max(2, min(img.width - tw - 2, int(x1)))
        ly = candidates_y[0]
        for cy_try in candidates_y:
            box_l = (lx, cy_try, lx + tw, cy_try + 12)
            if not any(not (box_l[2] < p[0] or box_l[0] > p[2] or box_l[3] < p[1] or box_l[1] > p[3]) for p in placed_labels):
                ly = cy_try
                break
        placed_labels.append((lx, ly, lx + tw, ly + 12))
        draw.rectangle([lx - 1, ly - 1, lx + tw, ly + 11], fill=(12, 12, 12))
        draw.text((lx, ly), tag, fill=col)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=92)


class CdpSession:
    def __init__(self, port: int = 9350):
        self.port = port
        self.proc = None
        self.ws = None
        self._mid = 0
        self.chrome_version = "unknown"

    async def start(self):
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        chrome = find_chrome()
        self.proc = subprocess.Popen([
            chrome,
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={PROFILE_DIR}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--autoplay-policy=no-user-gesture-required",
            "--window-size=1440,900",
            "about:blank",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=1) as resp:
                    ver = json.loads(resp.read().decode())
                    self.chrome_version = ver.get("Browser", "Chrome/unknown")
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=1) as resp:
                    tabs = json.loads(resp.read().decode())
                ws_url = next((t["webSocketDebuggerUrl"] for t in tabs if t.get("type") == "page"), None)
                if ws_url:
                    break
            except Exception:
                await asyncio.sleep(0.25)
        if not ws_url:
            raise RuntimeError("Failed to attach to Chrome CDP")
        self.ws = await websockets.connect(ws_url, max_size=50_000_000)
        await self.call("Page.enable")
        await self.call("DOM.enable")
        await self.call("Network.enable")
        await self.call("Accessibility.enable")
        await self.call("Browser.setPermission", {
            "origin": "https://www.youtube.com",
            "permission": {"name": "fullscreen", "allowWithoutGesture": True},
            "setting": "granted",
        })

    async def close(self):
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    async def call(self, method: str, params=None):
        self._mid += 1
        cid = self._mid
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result", {})

    async def eval(self, expr: str, user_gesture: bool = False, await_promise: bool = False):
        res = await self.call("Runtime.evaluate", {
            "expression": expr,
            "userGesture": user_gesture,
            "awaitPromise": await_promise,
            "returnByValue": True,
        })
        if "exceptionDetails" in res:
            print("[JS EVAL ERROR]", res["exceptionDetails"].get("text"), res["exceptionDetails"].get("exception", {}).get("description"), flush=True)
            return None
        return res.get("result", {}).get("value")

    async def set_theme_and_viewport(self, theme: str, viewport: tuple[int, int]):
        w, h = viewport
        pref_val = "f6=400&hl=en&gl=US" if theme == "dark" else "f6=80000&hl=en&gl=US"
        await self.call("Network.setCookie", {
            "name": "PREF", "value": pref_val, "domain": ".youtube.com", "path": "/",
        })
        await self.call("Emulation.setDeviceMetricsOverride", {
            "width": w, "height": h, "deviceScaleFactor": 1, "mobile": False
        })

    async def send_key(self, k: str, code: str, vk: int):
        await self.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": k, "code": code, "windowsVirtualKeyCode": vk})
        await self.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": k, "code": code, "windowsVirtualKeyCode": vk})

    async def move_mouse(self, x: float, y: float):
        await self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})

    async def click_at(self, x: float, y: float):
        await self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        await self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        await self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})

    async def snap_with_dom(self):
        shot = await self.call("Page.captureScreenshot", {"format": "png"})
        dom = await self.eval(DOM_COLLECT_JS)
        return base64.b64decode(shot["data"]), dom

    async def get_ax_tree(self):
        try:
            ax = await self.call("Accessibility.getFullAXTree", {"depth": 10})
            nodes = ax.get("nodes", [])
            compact = []
            for n in nodes[:800]:
                role = (n.get("role") or {}).get("value")
                name = (n.get("name") or {}).get("value")
                if name or role in {"button", "slider", "link", "RootWebArea", "generic"}:
                    compact.append({"nodeId": n.get("nodeId"), "role": role, "name": name, "ignored": n.get("ignored")})
            return compact
        except Exception:
            return []


class DesktopCollector:
    def __init__(self, quotas: dict[str, int]):
        self.quotas = dict(quotas)
        self.os_version = f"{platform.system()} {platform.release()} ({platform.version()})"
        for form in ("full_video", "short_video"):
            d = DATA_ROOT / form / "collected"
            (d / "images").mkdir(parents=True, exist_ok=True)
            (d / "accessibility").mkdir(parents=True, exist_ok=True)
            (d / "curation").mkdir(parents=True, exist_ok=True)
            (d / "curation" / "visual_audit_previews").mkdir(parents=True, exist_ok=True)
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        self.state = self._load_or_init_state()

    def _load_or_init_state(self):
        seen_hashes = set()
        seen_dhashes = []  # list of (full_dh, center_dh)
        bucket_counts = Counter()
        long_vids = set()
        shorts_vids = set()
        # Reconcile directly from saved collections on disk so state is always truthful
        for form in ("full_video", "short_video"):
            ann_path = DATA_ROOT / form / "collected" / "annotations.jsonl"
            ov_path = DATA_ROOT / form / "collected" / "curation" / "annotation_overrides.json"
            ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
            if ann_path.exists():
                for line in ann_path.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    rid = rec["record_id"]
                    status = ov.get(rid, {}).get("status", "needs_review")
                    if status in {"approved", "resolved", "needs_review"}:
                        seen_hashes.add(rec["image_sha256"])
                        ctx = rec["context"]
                        if "dhash_full" in ctx and "dhash_center" in ctx:
                            seen_dhashes.append((ctx["dhash_full"], ctx["dhash_center"]))
                        bucket = ctx.get("quota_bucket")
                        if bucket:
                            bucket_counts[bucket] += 1
                        vid = ctx.get("video_id")
                        if vid and not ctx.get("ad_visible"):
                            (long_vids if form == "full_video" else shorts_vids).add(vid)
        prior = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}
        return {
            "bucket_counts": dict(bucket_counts),
            "seen_hashes": list(seen_hashes),
            "seen_dhashes": seen_dhashes,
            "long_video_ids": sorted(long_vids),
            "shorts_video_ids": sorted(shorts_vids),
            "failed_events": prior.get("failed_events", []),
        }

    def save_state(self):
        STATE_FILE.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")

    def need(self, bucket: str) -> int:
        return max(0, self.quotas.get(bucket, 0) - self.state["bucket_counts"].get(bucket, 0))

    def total_remaining(self) -> int:
        return sum(self.need(b) for b in self.quotas)

    def log_excluded(self, rid: str, reason: str, detail: str = ""):
        with EXCLUDED_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"record_id": rid, "reason": reason, "detail": detail,
                                "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n")

    def is_duplicate(self, png_bytes: bytes) -> tuple[bool, str, int, int]:
        digest = sha256(png_bytes).hexdigest()
        if digest in self.state["seen_hashes"]:
            return True, "exact_sha256_duplicate", 0, 0
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            arr = np.asarray(im.convert("RGB"))
            if arr.std() < 6.0:
                return True, "blank_or_flat_frame", 0, 0
            fh = dhash(im, crop_center=False)
            ch = dhash(im, crop_center=True)
        for prev_f, prev_c in self.state["seen_dhashes"]:
            if (fh ^ prev_f).bit_count() <= 10 and (ch ^ prev_c).bit_count() <= 12:
                return True, "near_identical_frame", fh, ch
        return False, digest, fh, ch

    def record_capture(self, cdp: CdpSession, png_bytes: bytes, dom: dict, ax_nodes: list,
                       anns: list, size: tuple[int, int], bucket: str, display_mode: str,
                       expected_center: str | None) -> str | None:
        # Enforce strict separation between regular and ad buckets
        if dom.get("content_form") == "full_video":
            if dom.get("is_ad") and bucket.startswith("long_regular_"):
                sk = "skip" if dom.get("skip_state") == "available" else "countdown"
                alt = f"long_ad_{display_mode}_{sk}"
                if self.need(alt) <= 0:
                    return None
                bucket = alt
                expected_center = None
            elif (not dom.get("is_ad")) and bucket.startswith("long_ad_"):
                return None
        is_dup, info, fh, ch = self.is_duplicate(png_bytes)
        if is_dup:
            self.log_excluded("candidate_" + sha256(png_bytes).hexdigest()[:10], info, bucket)
            return None
        digest = info
        form = dom["content_form"]
        ts = datetime.now(timezone.utc)
        rid = f"youtube_win_{form}_{ts.strftime('%Y%m%d_%H%M%S')}_{digest[:8]}"
        coll = DATA_ROOT / form / "collected"
        img_path = coll / "images" / f"{rid}.png"
        ax_path = coll / "accessibility" / f"{rid}.json"

        img_path.write_bytes(png_bytes)
        # Verify written PNG integrity
        written_hash = sha256(img_path.read_bytes()).hexdigest()
        assert written_hash == digest

        center_anns = [a for a in anns if a.get("control_role") == "center_feedback"]
        observed_center = center_anns[0]["class"] if len(center_anns) == 1 else ("multiple" if center_anns else "none")
        has_skip = any(a["class"] == "skip_ad" for a in anns)
        has_playhead = any(a["class"] == "playhead" for a in anns)
        has_track = any(a["class"] in {"progress_bar", "ad_progress_bar"} for a in anns)

        # Save DOM + AX evidence
        sidecar = {
            "schema": "media_collector_accessibility_v1",
            "record_id": rid,
            "image_sha256": digest,
            "image_size": list(size),
            "coordinate_space": "image_pixels",
            "browser": cdp.chrome_version,
            "os_version": self.os_version,
            "page_url": dom.get("url"),
            "video_id": dom.get("video_id"),
            "elements": dom.get("candidates", []),
            "unmapped_controls": dom.get("unmapped", []),
            "ax_tree_sample": ax_nodes,
        }
        ax_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        vid = dom.get("video_id") or ""
        if dom.get("is_ad"):
            adv = re.sub(r"\W+", "_", (dom.get("advertiser") or "unknown").lower()).strip("_")[:24] or "unknown"
            source_group = f"ad_{adv}_{vid}"
        elif vid:
            source_group = f"{form}_{vid}"
        else:
            source_group = f"{form}_hash_{digest[:10]}"

        capture_state = (
            "ad_playing_skip_available" if has_skip else
            ("paused_controls_visible" if dom.get("playback_state") == "paused" else "playing_controls_visible")
        )

        record = {
            "record_id": rid,
            "image_sha256": digest,
            "canonical_source": f"data/platform_specialist_yolo/youtube/desktop/{form}/collected/images/{rid}.png",
            "captured_at": ts.isoformat(),
            "context": {
                "environment": "windows_chrome",
                "platform": "youtube",
                "device": "desktop",
                "device_key": f"win-chrome-{sha256(platform.node().encode()).hexdigest()[:12]}",
                "os_version": self.os_version,
                "browser": cdp.chrome_version,
                "content_form": form,
                "orientation": "landscape",
                "theme": dom.get("theme", "unknown"),
                "viewport": dom.get("viewport"),
                "device_pixel_ratio": dom.get("dpr", 1),
                "image_size": list(size),
                "source": dom.get("url", ""),
                "video_id": vid,
                "source_group": source_group,
                "playback_state": dom.get("playback_state", "unknown"),
                "center_glyph_expected": expected_center or "none",
                "center_glyph_observed": observed_center,
                "display_mode": display_mode,
                "fullscreen": bool(dom.get("fullscreen")),
                "fullscreen_kind": dom.get("fullscreen_kind", "none"),
                "ad_visible": bool(dom.get("is_ad")),
                "skip_state": dom.get("skip_state", "none"),
                "advertiser": dom.get("advertiser"),
                "muted": dom.get("muted"),
                "controls_visible": not dom.get("controls_autohide", False),
                "has_playhead": has_playhead,
                "has_track": has_track,
                "capture_state": capture_state,
                "quota_bucket": bucket,
                "dhash_full": fh,
                "dhash_center": ch,
            },
            "raw_annotations": anns,
            "raw_annotation_summary": dict(Counter(a["class"] for a in anns)),
            "unmapped_controls": dom.get("unmapped", []),
        }

        with (coll / "annotations.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

        # Save initial needs_review override entry (reviewer pass runs explicitly afterward!)
        ov_path = coll / "curation" / "annotation_overrides.json"
        ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
        ov[rid] = {
            "status": "needs_review",
            "notes": f"Captured for {bucket}; awaiting visual audit pass",
            "updated_at": ts.isoformat(),
            "curated_annotations": anns,
        }
        ov_path.write_text(json.dumps(ov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # Separate overlay preview (never inside images/)
        sub = "ads" if dom.get("is_ad") else ("shorts" if form == "short_video" else "long")
        draw_preview(png_bytes, anns, PREVIEWS_DIR / sub / f"{rid}.jpg")
        draw_preview(png_bytes, anns, coll / "curation" / "visual_audit_previews" / f"{rid}_DRAFT.png")

        self.state["seen_hashes"].append(digest)
        self.state["seen_dhashes"].append([fh, ch])
        self.state["bucket_counts"][bucket] = self.state["bucket_counts"].get(bucket, 0) + 1
        if vid and not dom.get("is_ad"):
            target_list = self.state["long_video_ids"] if form == "full_video" else self.state["shorts_video_ids"]
            if vid not in target_list:
                target_list.append(vid)
        self.save_state()
        return rid

    async def ensure_watch_ready(self, cdp: CdpSession, timeout: float = 16.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready = await cdp.eval(
                "!!(document.querySelector('#movie_player video')?.readyState >= 2 && document.querySelector('#movie_player .ytp-fullscreen-button'))"
            )
            if ready:
                return True
            await asyncio.sleep(0.4)
        return False

    async def ensure_shorts_ready(self, cdp: CdpSession, timeout: float = 14.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready = await cdp.eval(
                "!!(document.querySelector('ytd-shorts video')?.readyState >= 2)"
            )
            if ready:
                return True
            await asyncio.sleep(0.4)
        return False

    async def trigger_bezel_and_pick(self, cdp: CdpSession, desired_glyph: str, is_shorts: bool):
        """Force video into opposite playback state, trigger toggle + 5-frame burst, pick sharpest desired glyph."""
        if desired_glyph not in {"play", "pause"}:
            return None
        target_pre_paused = (desired_glyph == "play")  # To get Play glyph, pause first then press k/click to Play!
        cur_paused = await cdp.eval("""(() => {
            const v = Array.from(document.querySelectorAll('video')).find(x => x.getBoundingClientRect().width > 100) || document.querySelector('video');
            return v ? v.paused : null;
        })()""")
        if cur_paused is None:
            return None
        if cur_paused != target_pre_paused:
            await self._toggle_play_pause(cdp, is_shorts)
            await asyncio.sleep(0.95)  # Let intermediate bezel fade cleanly

        # Show controls by nudging mouse on player before action (for Long)
        if not is_shorts:
            await cdp.move_mouse(400, 320)
            await asyncio.sleep(0.15)
        await self._toggle_play_pause(cdp, is_shorts)

        best = None
        best_score = -1.0
        for f_idx in range(5):
            png_bytes, dom = await cdp.snap_with_dom()
            if dom:
                anns, sz = build_pixel_verified_annotations(png_bytes, dom)
                ctrs = [a for a in anns if a.get("control_role") == "center_feedback" and a["class"] == desired_glyph]
                if ctrs:
                    ev = str(ctrs[0].get("visible_evidence", ""))
                    m = re.search(r"([0-9.]+)", ev)
                    # Favor early frames when bezel is crisp & un-faded
                    score = (float(m.group(1)) if m else 50.0) * (1.0 - 0.06 * f_idx)
                    if score > best_score:
                        best_score = score
                        best = (png_bytes, dom, anns, sz)
            await asyncio.sleep(0.035)
        return best

    async def _toggle_play_pause(self, cdp: CdpSession, is_shorts: bool):
        if is_shorts:
            vr = await cdp.eval("""(() => {
                const v = Array.from(document.querySelectorAll('ytd-shorts video')).find(x => {
                    const r = x.getBoundingClientRect();
                    return r.width > 100 && r.bottom > innerHeight*0.2 && r.top < innerHeight*0.8;
                }) || document.querySelector('video');
                return v ? v.getBoundingClientRect().toJSON() : null;
            })()""")
            if vr and vr["width"] > 40:
                await cdp.click_at(vr["left"] + vr["width"] / 2, vr["top"] + vr["height"] / 2)
                return
        await cdp.send_key("k", "KeyK", 75)

    async def dismiss_popups(self, cdp: CdpSession):
        await cdp.eval("""(() => {
            document.querySelectorAll('ytd-mealbar-promo-renderer button, tp-yt-paper-dialog button, ytd-popup-container button').forEach(b => {
                const t = (b.innerText || b.getAttribute('aria-label') || '').toLowerCase();
                if (t.includes('no thanks') || t.includes('dismiss') || t === 'not now' || t === 'close') {
                    try { b.click(); } catch {}
                }
            });
        })()""", user_gesture=True)

    async def collect_one_long_video(self, cdp: CdpSession, vid: str, theme: str, viewport: tuple[int, int]):
        await cdp.set_theme_and_viewport(theme, viewport)
        await cdp.call("Page.navigate", {"url": f"https://www.youtube.com/watch?v={vid}"})
        if not await self.ensure_watch_ready(cdp):
            self.state["failed_events"].append({"vid": vid, "reason": "watch_not_ready"})
            return
        await self.dismiss_popups(cdp)

        # 1. Check natural ad right after load (handle multi-ad pods 1 of 2, 2 of 2)
        await asyncio.sleep(1.5)
        for attempt in range(6):
            is_ad = await cdp.eval("!!document.querySelector('#movie_player.ad-showing, #movie_player.ad-interrupting')")
            if not is_ad:
                break
            if sum(self.need(b) for b in self.quotas if b.startswith("long_ad_")) > 0:
                await self.handle_natural_ad(cdp)
            else:
                await cdp.eval("document.querySelector('#movie_player .ytp-skip-ad-button, #movie_player .ytp-ad-skip-button-modern')?.click()", user_gesture=True)
            await asyncio.sleep(1.2)

        await self.dismiss_popups(cdp)
        if await cdp.eval("!!document.querySelector('#movie_player.ad-showing, #movie_player.ad-interrupting')"):
            return
        # Skip further regular captures on this video if only ad buckets remain for Long
        if all(self.need(b) == 0 for b in self.quotas if b.startswith("long_regular_")):
            return

        # Confirm regular video is ready and seek a varied position (5%..75%) if duration known
        await self.ensure_watch_ready(cdp, timeout=8.0)
        await cdp.eval("""(() => {
            const v = document.querySelector('#movie_player video');
            if (v && isFinite(v.duration) && v.duration > 20) {
                const frac = 0.08 + Math.random() * 0.65;
                v.currentTime = v.duration * frac;
            }
        })()""")
        # Randomly mute ~40% of time and toggle captions ~25% for rich diversity
        if random.random() < 0.40:
            await cdp.send_key("m", "KeyM", 77)
        if random.random() < 0.25:
            await cdp.send_key("c", "KeyC", 67)
        await asyncio.sleep(0.8)

        # Pick which normal & fullscreen regular states still need filling (max 3 diverse states per video)
        captured_here = 0
        for display_mode, glyph_choices in (
            ("normal", ["long_regular_normal_pause", "long_regular_normal_play", "long_regular_normal_faded"]),
            ("fullscreen", ["long_regular_fullscreen_pause", "long_regular_fullscreen_play", "long_regular_fullscreen_faded"]),
        ):
            needed = [b for b in glyph_choices if self.need(b) > 0]
            if not needed:
                continue
            bucket = random.choice(needed)
            if display_mode == "fullscreen":
                await cdp.eval("document.querySelector('#movie_player .ytp-fullscreen-button')?.click()", user_gesture=True)
                await asyncio.sleep(0.9)
                is_fs = await cdp.eval("!!document.fullscreenElement")
                if not is_fs:
                    continue
            else:
                await cdp.eval("document.fullscreenElement && document.exitFullscreen()", await_promise=True)
                await asyncio.sleep(0.4)

            if bucket.endswith("_faded"):
                # Ensure playing, move mouse to corner, wait for controls & bezel to fade
                await cdp.eval("const v=document.querySelector('#movie_player video'); if(v && v.paused) v.play();")
                await cdp.move_mouse(2, 2)
                await asyncio.sleep(4.2)
                png_bytes, dom = await cdp.snap_with_dom()
                if dom:
                    anns, sz = build_pixel_verified_annotations(png_bytes, dom)
                    if not any(a.get("control_role") == "center_feedback" for a in anns):
                        ax = await cdp.get_ax_tree()
                        rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, bucket, display_mode, None)
                        if rid:
                            captured_here += 1
                            print(f"[SAVED] {bucket} -> {rid} ({len(anns)} boxes)", flush=True)
            else:
                desired = "pause" if bucket.endswith("_pause") else "play"
                res = await self.trigger_bezel_and_pick(cdp, desired, is_shorts=False)
                if res:
                    png_bytes, dom, anns, sz = res
                    ax = await cdp.get_ax_tree()
                    rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, bucket, display_mode, desired)
                    if rid:
                        captured_here += 1
                        print(f"[SAVED] {bucket} -> {rid} ({len(anns)} boxes)", flush=True)
            if captured_here >= 2:
                break

        await cdp.eval("document.fullscreenElement && document.exitFullscreen()", await_promise=True)

    async def handle_natural_ad(self, cdp: CdpSession):
        """Capture countdown and/or visible Skip Ad state in normal or fullscreen view."""
        # Decide whether normal or fullscreen needs ads more
        want_fs = (self.need("long_ad_fullscreen_skip") + self.need("long_ad_fullscreen_countdown")) > (
            self.need("long_ad_normal_skip") + self.need("long_ad_normal_countdown")
        )
        mode = "fullscreen" if want_fs else "normal"
        if want_fs:
            await cdp.eval("document.querySelector('#movie_player .ytp-fullscreen-button')?.click()", user_gesture=True)
            await asyncio.sleep(0.8)
            if not await cdp.eval("!!document.fullscreenElement"):
                mode = "normal"

        # Hover player briefly so ad player controls & track show cleanly
        await cdp.move_mouse(450, 340)
        await asyncio.sleep(0.25)

        cd_bucket = f"long_ad_{mode}_countdown"
        sk_bucket = f"long_ad_{mode}_skip"
        saved_cd = False
        for _ in range(18):  # up to ~9s bounded wait
            png_bytes, dom = await cdp.snap_with_dom()
            if not dom or not dom.get("is_ad"):
                break
            anns, sz = build_pixel_verified_annotations(png_bytes, dom)
            has_skip = any(a["class"] == "skip_ad" for a in anns)
            if not has_skip and not saved_cd and self.need(cd_bucket) > 0:
                ax = await cdp.get_ax_tree()
                rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, cd_bucket, mode, None)
                if rid:
                    saved_cd = True
                    print(f"[SAVED AD COUNTDOWN] {cd_bucket} -> {rid} ({len(anns)} boxes)", flush=True)
            if has_skip and self.need(sk_bucket) > 0:
                ax = await cdp.get_ax_tree()
                rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, sk_bucket, mode, None)
                if rid:
                    print(f"[SAVED AD SKIP] {sk_bucket} -> {rid} ({len(anns)} boxes)", flush=True)
                # Click Skip naturally if needed
                await cdp.eval("document.querySelector('#movie_player .ytp-skip-ad-button, #movie_player .ytp-ad-skip-button-modern')?.click()", user_gesture=True)
                break
            await asyncio.sleep(0.55)
        await cdp.eval("document.fullscreenElement && document.exitFullscreen()", await_promise=True)

    async def collect_shorts_batch(self, cdp: CdpSession, max_steps: int = 20):
        vp = random.choice(VIEWPORTS)
        theme = random.choice(["dark", "light"])
        await cdp.set_theme_and_viewport(theme, vp)
        await cdp.call("Page.navigate", {"url": "https://www.youtube.com/shorts"})
        if not await self.ensure_shorts_ready(cdp):
            return

        for step in range(max_steps):
            if all(self.need(b) == 0 for b in self.quotas if b.startswith("shorts_")):
                break
            # Alternate theme & viewport every ~6 Shorts
            if step > 0 and step % 6 == 0:
                vp = VIEWPORTS[(VIEWPORTS.index(vp) + 1) % len(VIEWPORTS)]
                theme = "light" if theme == "dark" else "dark"
                await cdp.set_theme_and_viewport(theme, vp)
                await cdp.call("Page.navigate", {"url": "https://www.youtube.com/shorts"})
                await self.ensure_shorts_ready(cdp)

            # Determine which Shorts bucket to capture on this Short
            shorts_buckets = [b for b in self.quotas if b.startswith("shorts_") and self.need(b) > 0]
            if not shorts_buckets:
                break
            bucket = random.choice(shorts_buckets)
            is_fs_target = "_fullscreen_" in bucket

            if random.random() < 0.35:
                await cdp.send_key("m", "KeyM", 77)

            fs_kind = "none"
            if is_fs_target:
                clicked_native = await cdp.eval("""(() => {
                    const bs = Array.from(document.querySelectorAll('ytd-shorts button[aria-label*="Enter Full Screen"], ytd-shorts button[aria-label*="Full screen"]'));
                    const b = bs.find(el => {
                        const r = el.getBoundingClientRect();
                        return r.width > 10 && r.left > 0 && r.top >= 0 && r.bottom <= innerHeight;
                    });
                    if (b) { b.click(); return true; }
                    return false;
                })()""", user_gesture=True)
                await asyncio.sleep(0.8)
                if clicked_native and await cdp.eval("!!document.fullscreenElement"):
                    fs_kind = "player"
                else:
                    # Fallback to browser fullscreen safely inside try/catch; skip if not granted
                    fs_ok = await cdp.eval("""(async () => {
                        try {
                            await document.documentElement.requestFullscreen();
                            return !!document.fullscreenElement;
                        } catch { return false; }
                    })()""", user_gesture=True, await_promise=True)
                    if not fs_ok:
                        await asyncio.sleep(0.3)
                        await cdp.send_key("ArrowDown", "ArrowDown", 40)
                        await asyncio.sleep(2.0)
                        continue
                    fs_kind = "browser"

            display_mode = "fullscreen" if is_fs_target else "normal"
            if bucket.endswith("_faded"):
                await cdp.move_mouse(2, 2)
                await asyncio.sleep(3.2)
                png_bytes, dom = await cdp.snap_with_dom()
                if dom:
                    if is_fs_target and not dom.get("fullscreen"):
                        continue
                    dom["fullscreen_kind"] = fs_kind if dom.get("fullscreen") else "none"
                    anns, sz = build_pixel_verified_annotations(png_bytes, dom)
                    if not any(a.get("control_role") == "center_feedback" for a in anns):
                        ax = await cdp.get_ax_tree()
                        rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, bucket, display_mode, None)
                        if rid:
                            print(f"[SAVED] {bucket} -> {rid} ({len(anns)} boxes)", flush=True)
            else:
                desired = "pause" if bucket.endswith("_pause") else "play"
                res = await self.trigger_bezel_and_pick(cdp, desired, is_shorts=True)
                if res:
                    png_bytes, dom, anns, sz = res
                    if is_fs_target and not dom.get("fullscreen"):
                        continue
                    dom["fullscreen_kind"] = fs_kind if dom.get("fullscreen") else "none"
                    ax = await cdp.get_ax_tree()
                    rid = self.record_capture(cdp, png_bytes, dom, ax, anns, sz, bucket, display_mode, desired)
                    if rid:
                        print(f"[SAVED] {bucket} -> {rid} ({len(anns)} boxes)", flush=True)

            await cdp.eval("document.fullscreenElement && document.exitFullscreen()", await_promise=True)
            await asyncio.sleep(0.35)
            # Advance to next Short!
            await cdp.send_key("ArrowDown", "ArrowDown", 40)
            await asyncio.sleep(2.2)


async def run_collection(mode: str = "pilot", max_rounds: int = 30):
    quotas = PILOT_QUOTAS if mode == "pilot" else FULL_QUOTAS
    collector = DesktopCollector(quotas)
    if collector.total_remaining() == 0:
        print("All quotas already fulfilled!", collector.state["bucket_counts"])
        return

    import urllib.parse
    cdp = CdpSession()
    await cdp.start()
    try:
        # Build a diverse English video pool from curated seeds + YouTube Search results
        vid_pool = list(SEED_LONG_IDS)
        random.shuffle(vid_pool)
        await cdp.set_theme_and_viewport("dark", (1440, 900))
        for q in random.sample(SEED_LONG_QUERIES, 4):
            q_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(q)
            await cdp.call("Page.navigate", {"url": q_url})
            await asyncio.sleep(2.5)
            found = await cdp.eval("""(() => Array.from(document.querySelectorAll('ytd-video-renderer a#video-title'))
                .map(a => (a.getAttribute('href')||'').match(/v=([A-Za-z0-9_-]{11})/)?.[1])
                .filter(Boolean).slice(0, 12))()""") or []
            for fid in found:
                if fid not in vid_pool:
                    vid_pool.append(fid)

        round_idx = 0
        no_progress_rounds = 0
        while collector.total_remaining() > 0 and round_idx < max_rounds:
            round_idx += 1
            before_rem = collector.total_remaining()
            long_need = sum(collector.need(b) for b in quotas if b.startswith("long_"))
            shorts_need = sum(collector.need(b) for b in quotas if b.startswith("shorts_"))
            reg_long_need = sum(collector.need(b) for b in quotas if b.startswith("long_regular_"))
            ad_need = sum(collector.need(b) for b in quotas if b.startswith("long_ad_"))
            print(f"\n=== Round {round_idx}: remaining long={long_need} (reg={reg_long_need}, ad={ad_need}), shorts={shorts_need} ===", flush=True)

            if long_need > 0:
                if not vid_pool:
                    q = random.choice(SEED_LONG_QUERIES)
                    await cdp.call("Page.navigate", {"url": "https://www.youtube.com/results?search_query=" + urllib.parse.quote(q)})
                    await asyncio.sleep(2.5)
                    vid_pool = await cdp.eval("""(() => Array.from(document.querySelectorAll('ytd-video-renderer a#video-title'))
                        .map(a => (a.getAttribute('href')||'').match(/v=([A-Za-z0-9_-]{11})/)?.[1])
                        .filter(Boolean))()""") or list(SEED_LONG_IDS)
                    random.shuffle(vid_pool)

                vid = vid_pool.pop(0)
                if vid in collector.state["long_video_ids"] and len(vid_pool) > 5:
                    # Prefer fresh distinct video IDs
                    vid = vid_pool.pop(0)
                vp = VIEWPORTS[round_idx % len(VIEWPORTS)]
                theme = "dark" if (round_idx % 2 == 0) else "light"
                await collector.collect_one_long_video(cdp, vid, theme, vp)

                # If we still specifically need ads, click sidebar recommendations (real click -> higher natural ad rate!)
                ad_need = sum(collector.need(b) for b in quotas if b.startswith("long_ad_"))
                if ad_need > 0:
                    clicks = 4 if reg_long_need == 0 else (2 if round_idx % 2 == 0 else 0)
                    for c_i in range(clicks):
                        if sum(collector.need(b) for b in quotas if b.startswith("long_ad_")) == 0:
                            break
                        next_vp = VIEWPORTS[(round_idx + c_i + 1) % len(VIEWPORTS)]
                        next_theme = "light" if ((round_idx + c_i) % 2 == 0) else "dark"
                        await cdp.set_theme_and_viewport(next_theme, next_vp)
                        clicked = await cdp.eval("""(() => {
                            const as = Array.from(document.querySelectorAll('#secondary a#thumbnail[href*="/watch?v="], ytd-compact-video-renderer a#thumbnail[href*="/watch?v="]'));
                            const c = as[Math.floor(Math.random() * Math.min(8, as.length))];
                            if (c) { c.click(); return c.href; }
                            return null;
                        })()""", user_gesture=True)
                        if not clicked:
                            break
                        await asyncio.sleep(4.0)
                        if await cdp.eval("!!document.querySelector('#movie_player.ad-showing, #movie_player.ad-interrupting')"):
                            await collector.handle_natural_ad(cdp)

            if shorts_need > 0:
                await collector.collect_shorts_batch(cdp, max_steps=min(24, shorts_need + 4))

            after_rem = collector.total_remaining()
            if after_rem >= before_rem:
                no_progress_rounds += 1
                if reg_long_need == 0 and shorts_need == 0 and no_progress_rounds % 3 == 2:
                    await cdp.call("Network.clearBrowserCookies")
                    await cdp.set_theme_and_viewport("dark" if no_progress_rounds % 2 == 0 else "light", VIEWPORTS[round_idx % len(VIEWPORTS)])
                    await cdp.call("Page.navigate", {"url": "https://www.youtube.com/"})
                    await asyncio.sleep(3.5)
                    for _ in range(3):
                        clicked = await cdp.eval("""(() => {
                            const as = Array.from(document.querySelectorAll('a[href*="/watch?v="]')).filter(a => {
                                const r = a.getBoundingClientRect();
                                return r.width > 80 && r.height > 30 && r.top > 60 && r.top < 800;
                            });
                            const c = as[Math.floor(Math.random() * Math.min(10, as.length))];
                            if (c) { c.click(); return c.href; }
                            return null;
                        })()""", user_gesture=True)
                        if clicked:
                            await asyncio.sleep(4.2)
                            if await cdp.eval("!!document.querySelector('#movie_player.ad-showing, #movie_player.ad-interrupting')"):
                                await collector.handle_natural_ad(cdp)
                                break
                if reg_long_need == 0 and shorts_need == 0 and no_progress_rounds >= 22:
                    print(f"[INFO] Bounded ad search limit reached ({no_progress_rounds} rounds with 0 new ads); saving completed work.", flush=True)
                    break
            else:
                no_progress_rounds = 0
    finally:
        await cdp.close()
        collector.save_state()
        print("FINAL BUCKET COUNTS:", json.dumps(collector.state["bucket_counts"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--max-rounds", type=int, default=60)
    args = parser.parse_args()
    asyncio.run(run_collection(args.mode, args.max_rounds))


if __name__ == "__main__":
    main()
