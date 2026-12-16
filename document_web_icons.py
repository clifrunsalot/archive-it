"""Shared SVG icon sprite for the browser interface.

Buttons reference a symbol with ``<svg class="icon"><use href="#icon-NAME"/></svg>``.
Every icon uses a 24-pixel grid and is drawn with the current text colour.
"""

import re

_DOCUMENT = '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>'
_FOLDER = '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
_PERSON = '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/>'

ICONS = {
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "arrow-down": '<path d="M12 5v14m7-7-7 7-7-7"/>',
    "arrow-left": '<path d="M19 12H5m7 7-7-7 7-7"/>',
    "arrow-right": '<path d="M5 12h14m-7-7 7 7-7 7"/>',
    "arrow-up": '<path d="M12 19V5m-7 7 7-7 7 7"/>',
    "ask": '<path d="M20 15a2 2 0 0 1-2 2H8l-4 4V6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2z"/>',
    "braces": '<path d="M8 4H7a2 2 0 0 0-2 2v4l-2 2 2 2v4a2 2 0 0 0 2 2h1m8-16h1a2 2 0 0 1 2 2v4l2 2-2 2v4a2 2 0 0 1-2 2h-1"/>',
    "calculator": '<rect x="5" y="2.5" width="14" height="19" rx="2"/>'
                  '<path d="M8.5 6.5h7M8.5 11h.01M12 11h.01M15.5 11h.01M8.5 14.5h.01M12 14.5h.01'
                  'M15.5 14.5h.01M8.5 18h.01M12 18h.01M15.5 18h.01"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "check-circle": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "chevron-left": '<path d="m15 18-6-6 6-6"/>',
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
    "chevrons-left": '<path d="m11 17-5-5 5-5m7 10-5-5 5-5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "close": '<path d="M18 6 6 18M6 6l12 12"/>',
    "compare": '<rect x="3" y="4" width="7.5" height="16" rx="1.5"/><rect x="13.5" y="4" width="7.5" height="16" rx="1.5"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
                '<path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "deselect-all": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M8 12h8"/>',
    "document": _DOCUMENT + '<path d="M9 13h6M9 17h6"/>',
    "eraser": '<path d="M3.5 15 13 5.5l6 6-8.5 8.5h-2zM8 10.5l6 6M10.5 20H20"/>',
    "eye": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "file-plus": _DOCUMENT + '<path d="M12 11v6m-3-3h6"/>',
    "filter": '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
    "fit": '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
    "folder": _FOLDER,
    "folder-plus": _FOLDER + '<path d="M12 10.5v6m-3-3h6"/>',
    "go": '<circle cx="12" cy="12" r="9"/><path d="M8 12h8m-3.5-3.5L16 12l-3.5 3.5"/>',
    "home": '<path d="m3 10.5 9-7.5 9 7.5M5 9v11h5v-6h4v6h5V9"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="m21 16-5-5-9 9"/>',
    "import": '<path d="M12 3v12m-4-4 4 4 4-4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    "key": '<circle cx="7.5" cy="15.5" r="4.5"/><path d="M10.7 12.3 20 3m-4 4 3 3m-5-1 2 2"/>',
    "list": '<path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"/>',
    "list-checks": '<path d="m3 7 2 2 3-3m-5 9 2 2 3-3m4-7h9m-9 8h9"/>',
    "maximize": '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>',
    "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
    "minimize": '<path d="M4 14h6v6m10-10h-6V4m0 6 7-7M3 21l7-7"/>',
    "pencil": '<path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    "play": '<path d="M7 4.5v15a1 1 0 0 0 1.5.9l12-7.5a1 1 0 0 0 0-1.8l-12-7.5A1 1 0 0 0 7 4.5z"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.3-4.9L3 9M3 4v5h5m-4 4a8 8 0 0 0 14.3 4.9L21 15m0 5v-5h-5"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 2.6-6.4L3 8M3 3v5h5"/>',
    "save": '<path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v5h8M7 21v-7h10v7"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
    "select-all": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="m8 12 3 3 5-6"/>',
    "send": '<path d="M21 3 10 14M21 3l-7 18-4-7-7-4z"/>',
    "settings": '<path d="M10 4.7 10.4 2.1h3.2l.4 2.6 1.8.7 2.1-1.5 2.2 2.2-1.5 2.1.7 1.8 2.6.4v3.2l-2.6.4-.7 1.8 '
                '1.5 2.1-2.2 2.2-2.1-1.5-1.8.7-.4 2.6h-3.2l-.4-2.6-1.8-.7-2.1 1.5-2.2-2.2 1.5-2.1-.7-1.8-2.6-.4v-3.2'
                'l2.6-.4.7-1.8-1.5-2.1 2.2-2.2 2.1 1.5z"/><circle cx="12" cy="12" r="3"/>',
    "shield-check": '<path d="M12 3 4 6v6c0 5 3.4 8 8 9 4.6-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
    "sign-in": '<path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4M10 17l5-5-5-5m5 5H3"/>',
    "sign-out": '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4m7 14 5-5-5-5m5 5H9"/>',
    "sliders": '<path d="M4 6h9m4 0h3M4 12h3m4 0h9M4 18h11m4 0h1"/>'
               '<circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "star": '<path d="m12 3 2.8 5.9 6.2.7-4.6 4.3 1.2 6.2L12 17l-5.6 3.1 1.2-6.2L3 9.6l6.2-.7z"/>',
    "stop": '<circle cx="12" cy="12" r="9"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
    "summarize": '<path d="M4 6h16M4 10h16M4 14h10M4 18h7"/>',
    "trash": '<path d="M4 7h16m-10 4v6m4-6v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/>',
    "undo": '<path d="M9 14 4 9l5-5M4 9h11a5 5 0 0 1 0 10h-3"/>',
    "user-plus": _PERSON + '<path d="M19 8v6m-3-3h6"/>',
    "users": _PERSON + '<path d="M16 4.6a3.5 3.5 0 0 1 0 6.8m2 2.8a6.5 6.5 0 0 1 3.5 5.8"/>',
    "zoom-in": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4M8 11h6m-3-3v6"/>',
    "zoom-out": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4M8 11h6"/>',
}

ICON_CSS = (".icon-sprite { position: absolute; width: 0; height: 0; overflow: hidden; }\n"
            ".icon { display: block; flex: none; width: 18px; height: 18px; fill: none; stroke: currentColor; "
            "stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }")


_TOKEN = re.compile(r"\{\{icon:([a-z-]+)\}\}")


def render_icons(html):
    """Replace ``{{icon:NAME}}`` tokens with sprite references; unknown names raise ``KeyError``."""
    return _TOKEN.sub(lambda match: icon(match.group(1)), html)


def icon_sprite(names=None):
    """Return a hidden SVG sprite containing the named icons, or every icon."""
    selected = ICONS if names is None else {name: ICONS[name] for name in names}
    symbols = "".join(f'<symbol id="icon-{name}" viewBox="0 0 24 24">{body}</symbol>' for name, body in selected.items())
    return f'<svg class="icon-sprite" aria-hidden="true" focusable="false">{symbols}</svg>'


def icon(name):
    """Return decorative markup that references one sprite icon."""
    if name not in ICONS:
        raise KeyError(name)
    return f'<svg class="icon" aria-hidden="true" focusable="false"><use href="#icon-{name}"/></svg>'


ICON_SPRITE = icon_sprite()
