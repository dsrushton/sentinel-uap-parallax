"""The desktop app: browse finds, see each one as captured and rebuilt, fetch and scan more.

Searching and scanning run as child processes (`python -m spx ...`), so the window stays
responsive and the same commands work from a terminal.
"""

from __future__ import annotations

import sys

import numpy as np
from PySide6.QtCore import QDate, QPointF, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDateEdit, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QInputDialog, QMessageBox, QPlainTextEdit, QPushButton, QSlider, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from pyproj import Transformer

from . import render, search
from . import config
from .config import AOIS, BANDS, BAND_NAMES, DEFAULT_AOI, LAND_AOIS, ROOT
from .annotate import link_passes, mark_clouds, set_cloud_label
from .mapview import MapView, from_home
from . import compelling, motion, store
from .scan import cache_file, load_results
from .store import pass_key

# Same palette as the CADORS map.
BG, PANEL, PANEL2, LINE = "#141517", "#1c1d20", "#232529", "#34363c"
FG, DIM, MUTE, ACC, HOT = "#ecebe7", "#a3a39b", "#74756f", "#3987e5", "#d95926"

STYLE = f"""
* {{ font-family: system-ui, sans-serif; font-size: 13px; color: {FG}; }}
QMainWindow, QWidget#main {{ background: {BG}; }}
QWidget#side {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
QLabel#h1 {{ font-size: 16px; font-weight: 650; }}
QLabel#sub, QLabel.dim {{ color: {DIM}; font-size: 12px; }}
QLabel#h2 {{ color: {MUTE}; font-size: 10.5px; font-weight: 600; letter-spacing: 1px; }}
QLabel#cap {{ color: {DIM}; font-size: 12px; }}
QLabel#big {{ font-size: 22px; font-weight: 650; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {LINE}; border-radius: 6px;
  padding: 5px 10px; color: {DIM}; }}
QPushButton:hover {{ color: {FG}; }}
QPushButton:checked {{ color: {FG}; border-color: #5d6068; background: #2b2d32; }}
QPushButton:disabled {{ color: {MUTE}; }}
QCheckBox {{ spacing: 8px; padding: 4px 0; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #5d6068; border-radius: 4px;
  background: {PANEL2}; }}
QCheckBox::indicator:checked {{ background: {HOT}; border-color: {HOT}; }}
QComboBox, QDateEdit, QSpinBox {{ background: {PANEL2}; border: 1px solid {LINE};
  border-radius: 6px; padding: 4px 8px; }}
QComboBox QAbstractItemView {{ background: {PANEL2}; selection-background-color: #2b2d32; }}
QListWidget {{ background: {PANEL}; border: none; border-top: 1px solid {LINE}; outline: 0; }}
QListWidget::item {{ padding: 7px 12px; border-bottom: 1px solid #26282c; }}
QListWidget::item:selected, QListWidget::item:hover {{ background: {PANEL2}; color: {FG}; }}
QPlainTextEdit {{ background: {BG}; border: 1px solid {LINE}; border-radius: 6px;
  font-family: monospace; font-size: 11.5px; color: {DIM}; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px; background: {ACC}; }}
QSplitter::handle {{ background: {LINE}; }}
"""


def corners(res: dict) -> list[tuple[float, float]]:
    """The part of a scene that was read for its search area, as (lat, lon) for NW, NE, SE, SW."""
    if "_corners" not in res:
        from rasterio.warp import transform
        win = res["window"]
        a, _, x0, _, e, y0 = win["transform"]
        h, w = win["shape"]
        xs, ys = [x0, x0 + a * w, x0 + a * w, x0], [y0, y0, y0 + e * h, y0 + e * h]
        lon, lat = transform(win["crs"], "EPSG:4326", xs, ys)
        res["_corners"] = list(zip(lat, lon))
    return res["_corners"]


def qimage(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    if a.ndim == 2:
        return QImage(a.data, a.shape[1], a.shape[0], a.shape[1], QImage.Format_Grayscale8).copy()
    return QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1], QImage.Format_RGB888).copy()


class Picture(QWidget):
    """An image scaled to fit, sharp pixels, with optional marks drawn in image coordinates."""

    clicked = Signal(float, float)

    def __init__(self, smooth=False, min_size=120):
        super().__init__()
        self.img: QImage | None = None
        self.smooth = smooth
        self.marks: list[tuple[float, float, str, bool]] = []  # x, y, colour, selected
        self.arrow: tuple[float, float, float] | None = None  # x, y, heading
        self.fan: list[float] = []  # headings if it was higher up, drawn from the arrow's start
        self.setMinimumSize(min_size, min_size)

    def set(self, a: np.ndarray | None):
        self.img = qimage(a) if a is not None else None
        self.update()

    def _rect(self) -> QRectF:
        s = min(self.width() / self.img.width(), self.height() / self.img.height())
        w, h = self.img.width() * s, self.img.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        if self.img is None:
            return
        r = self._rect()
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.smooth)
        p.drawImage(r, self.img)
        p.setRenderHint(QPainter.Antialiasing)
        s = r.width() / self.img.width()
        for x, y, col, sel in self.marks:
            c = QPointF(r.x() + x * s, r.y() + y * s)
            p.setPen(QPen(QColor(FG if sel else col), 2))
            p.setBrush(QColor(col) if sel else Qt.NoBrush)
            p.drawEllipse(c, 7 if sel else 5, 7 if sel else 5)
        if self.arrow:
            x, y, hdg = self.arrow
            c = QPointF(r.x() + x * s, r.y() + y * s)
            t = np.radians(hdg)
            d = QPointF(np.sin(t), -np.cos(t))
            n = QPointF(-d.y(), d.x())
            p.setPen(QPen(QColor(ACC), 1.5))
            for h in self.fan:
                a = np.radians(h)
                e = QPointF(np.sin(a), -np.cos(a))
                p.drawLine(c + e * 10, c + e * 34)
            tip = c + d * 34
            p.setPen(QPen(QColor(HOT), 2))
            p.drawLine(c + d * 10, tip)
            p.setBrush(QColor(HOT))
            p.drawPolygon(QPolygonF([tip, tip - d * 8 + n * 4, tip - d * 8 - n * 4]))

    def mousePressEvent(self, e):
        if self.img is None:
            return
        r = self._rect()
        s = r.width() / self.img.width()
        self.clicked.emit((e.position().x() - r.x()) / s, (e.position().y() - r.y()) / s)


def h2(text):
    w = QLabel(text.upper())
    w.setObjectName("h2")
    return w


def titled(title, widget, note=""):
    box = QVBoxLayout()
    box.setSpacing(4)
    lab = QLabel(title + (f"  <span style='color:{MUTE}'>{note}</span>" if note else ""))
    lab.setObjectName("cap")
    box.addWidget(lab)
    box.addWidget(widget, 1)
    return box


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Parallax")
        self.resize(1500, 900)
        self.results: list[dict] = []
        self.rows: list[tuple[dict, dict]] = []  # (scene result, find) as listed
        self.proc: QProcess | None = None
        self.dates: dict[str, list[dict]] = {}
        self.date: str | None = None
        self._zoom_on_pick = True
        self.queue: list[list[str]] = []

        split = QSplitter()
        split.addWidget(self._side())
        split.addWidget(self._main())
        split.setSizes([330, 1170])
        split.setCollapsible(0, False)
        self.setCentralWidget(split)
        self.reload()
        # A scan run outside the app (from the command line) adds results while the window is
        # open. Look every few seconds and take them in.
        self._seen = self._newest()
        self._watch = QTimer(self)
        self._watch.timeout.connect(self._check_new)
        self._watch.start(8000)

    def _newest(self) -> float:
        files = store.RUNS.glob("*/*/result.json") if store.RUNS.exists() else []
        return max((f.stat().st_mtime for f in files), default=0.0)

    def _check_new(self):
        newest = self._newest()
        if newest > self._seen and self.proc is None:
            self._seen = newest
            m, keep = self.map, (self.date, self.map.cx, self.map.cy, self.map.z)
            self.reload_keep()  # this goes to the selected find: come back to what was on show
            if keep[0] in self.dates:
                self.date = keep[0]
            m.cx, m.cy, m.z = keep[1:]
            self.show_date()

    # ---- layout

    def _side(self):
        side = QWidget()
        side.setObjectName("side")
        side.setMinimumWidth(300)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        top = QVBoxLayout()
        top.setContentsMargins(16, 14, 16, 10)
        top.setSpacing(6)
        t = QLabel("Parallax")
        t.setObjectName("h1")
        self.count = QLabel()
        self.count.setObjectName("sub")
        self.count.setWordWrap(True)
        top.addWidget(t)
        top.addWidget(self.count)

        top.addSpacing(6)
        # One choice of when and where, obeyed by the list and the map alike.
        top.addWidget(h2("When"))
        self.year, self.month, self.day, self.day_to = QComboBox(), QComboBox(), QComboBox(), QComboBox()
        for name, box in (("year", self.year), ("month", self.month), ("day", self.day), ("to", self.day_to)):
            box.setMaxVisibleItems(32)
            box.activated.connect(lambda _=0, name=name: self.pick_when(name))
        self.day_to.setToolTip("Pick a second day to show every pass from the first day to this one.")
        for a, b in ((self.year, self.month), (self.day, self.day_to)):
            row = QHBoxLayout()
            row.setSpacing(5)
            row.addWidget(a, 1)
            row.addWidget(b, 1)
            top.addLayout(row)
        top.addWidget(h2("Where"))
        self.tile = QComboBox()
        self.tile.setMaxVisibleItems(32)
        self.tile.setToolTip("One of the satellite's 110 km tiles, or all of them. Only tiles with\n"
                             "scenes in the chosen days are listed.")
        self.tile.activated.connect(lambda _=0: self.pick_when("tile"))
        top.addWidget(self.tile)

        top.addWidget(h2("Colour copies"))
        row = QHBoxLayout()
        row.setSpacing(5)
        self.b3 = QPushButton("3 or 4 bands")
        self.b4 = QPushButton("All 4 bands")
        for b in (self.b3, self.b4):
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(self.refill)
            row.addWidget(b)
        self.b3.setChecked(True)
        top.addLayout(row)

        top.addWidget(h2("Flight match"))
        row = QHBoxLayout()
        row.setSpacing(5)
        self.match = {}
        for key, text in (("all", "All"), ("none", "No match"), ("matched", "Matched")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.set_match(k))
            row.addWidget(b)
            self.match[key] = b
        self.match["all"].setChecked(True)
        self.match_mode = "all"
        top.addLayout(row)

        top.addWidget(h2("Kind"))
        self.kind = QComboBox()
        for text, key in (("All kinds", "all"), ("Compelling", "compelling"), ("Curved tracks", "curved"),
                          ("Standing still or drifting", "still"), ("Hot in infrared", "hot"),
                          ("Seen in two passes", "twice"),
                          ("Cloud, most likely", "cloud")):
            self.kind.addItem(text, key)
        self.kind.currentIndexChanged.connect(self.refill)
        top.addWidget(self.kind)
        self.clouds = QCheckBox("Show cloud")
        self.clouds.setToolTip("Finds with two or more signs of being cloud are hidden from the\n"
                               "list and the map unless this is ticked. They are kept, not deleted.")
        self.clouds.clicked.connect(self.refill)
        top.addWidget(self.clouds)

        self.speed_lab = h2("Apparent speed")
        top.addWidget(self.speed_lab)
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(0, 1000)
        self.speed.valueChanged.connect(self.refill)
        top.addWidget(self.speed)
        v.addLayout(top)

        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.ElideRight)
        self.list.currentRowChanged.connect(self.show_find)
        v.addWidget(self.list, 1)

        get = QVBoxLayout()
        get.setContentsMargins(16, 10, 16, 14)
        get.setSpacing(6)
        get.addWidget(h2("Get more scenes"))
        g = QGridLayout()
        g.setSpacing(5)
        self.area = QComboBox()
        self.area.addItems(list(AOIS))
        self.area.setCurrentText(DEFAULT_AOI)
        self.d0 = QDateEdit(QDate.currentDate().addMonths(-2))
        self.d1 = QDateEdit(QDate.currentDate())
        for d in (self.d0, self.d1):
            d.setCalendarPopup(True)
            d.setDisplayFormat("yyyy-MM-dd")
        self.cloud = QSpinBox()
        self.cloud.setRange(1, 100)
        self.cloud.setValue(15)
        self.cloud.setSuffix(" % cloud max")
        g.addWidget(self.d0, 0, 0)
        g.addWidget(self.d1, 0, 1)
        g.addWidget(self.area, 1, 0)
        g.addWidget(self.cloud, 1, 1)
        get.addLayout(g)
        self.draw = QPushButton("Draw a new search area")
        self.draw.setCheckable(True)
        self.draw.setToolTip("Press, then drag a box on the map. You are asked for a name, and the\n"
                             "box is saved as a search area. Esc cancels.")
        get.addWidget(self.draw)
        self.land = QCheckBox("Search over land")
        self.land.setToolTip("Off: open water only, the sea search. On: every pixel, with the "
                             "land search. Each area starts on its usual setting.")
        self.area.currentTextChanged.connect(lambda a: self.land.setChecked(a in LAND_AOIS))
        self.land.setChecked(DEFAULT_AOI in LAND_AOIS)
        get.addWidget(self.land)
        self.go = QPushButton("Find and scan")
        self.go.clicked.connect(self.fetch)
        get.addWidget(self.go)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(92)
        self.log.setPlaceholderText("Progress shows here. About 30 seconds a scene.")
        get.addWidget(self.log)
        v.addLayout(get)
        return side

    def _main(self):
        main = QWidget()
        main.setObjectName("main")
        h = QHBoxLayout(main)
        h.setContentsMargins(0, 0, 12, 0)
        h.setSpacing(12)

        self.map = MapView()
        self.map.findClicked.connect(self.pick_on_map)
        self.map.dateStep.connect(self.step_date)
        self.map.keepToggled.connect(self.keep_pass)
        self.draw.clicked.connect(self.map.set_drawing)
        self.map.drawingChanged.connect(self.draw.setChecked)
        self.map.areaDrawn.connect(self.name_area)

        self.cap = Picture()
        self.reb = Picture(smooth=True)
        low = QWidget()
        lg = QHBoxLayout(low)
        lg.setContentsMargins(14, 8, 0, 10)
        lg.setSpacing(12)
        box = titled("As captured", self.cap, "800 m across. Blue: if higher")
        self.nir_btn = QPushButton("Near-infrared: magenta")
        self.nir_btn.setCheckable(True)
        self.nir_btn.setChecked(True)
        self.nir_btn.clicked.connect(self.redraw_captured)
        self.heat_btn = QPushButton("Heat: orange and white")
        self.heat_btn.setCheckable(True)
        self.heat_btn.setChecked(True)
        self.heat_btn.clicked.connect(self.redraw_captured)
        self.nir_btn.setToolTip("Show the near-infrared copy in magenta.")
        self.heat_btn.setToolTip("Show the two heat-band copies: 1.6 micrometres in orange, "
                                 "2.2 in white.")
        btns = QVBoxLayout()  # one above the other, so the words fit in a narrow window
        btns.setSpacing(5)
        btns.addWidget(self.nir_btn)
        btns.addWidget(self.heat_btn)
        box.addLayout(btns)
        lg.addLayout(box, 3)
        lg.addLayout(titled("Rebuilt", self.reb, "copies laid on top of each other"), 3)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.mono = {}
        for i, b in enumerate(BANDS):
            self.mono[b] = Picture(min_size=70)
            grid.addLayout(titled(b.capitalize(), self.mono[b], BAND_NAMES[b]), i // 2, i % 2)
        lg.addLayout(grid, 2)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.map)
        split.addWidget(low)
        split.setSizes([560, 300])
        h.addWidget(split, 1)

        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(330)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(14, 12, 14, 12)
        self.title = QLabel("No finds yet")
        self.title.setObjectName("big")
        self.title.setWordWrap(True)
        self.facts = QLabel()
        self.facts.setTextFormat(Qt.RichText)
        self.facts.setWordWrap(True)
        self.facts.setTextInteractionFlags(Qt.TextSelectableByMouse)
        keys = QLabel("<b>Map keys</b><br>Arrows: jump a screen &nbsp;·&nbsp; + − zoom<br>"
                      ", . : pass before / after, within the days chosen<br>F or click in the square: rebuilt / as captured<br>"
                      "B: imagery on / off &nbsp;·&nbsp; Home: search area")
        keys.setStyleSheet(f"color:{MUTE};font-size:11.5px")
        keys.setWordWrap(True)
        self.star = QCheckBox("Compelling")
        self.star.setToolTip("Tick to put this find in the compelling folder, untick to take it out.")
        self.star.clicked.connect(self.mark)
        self.cloud_box = QCheckBox("Cloud")
        self.cloud_box.setToolTip("Tick if this is cloud, untick if it is not. Your answer wins over\n"
                                  "the rule and is saved. Cloud is hidden unless Show cloud is ticked.")
        self.cloud_box.clicked.connect(self.mark_cloud)
        self.star_note = QLabel()
        self.star_note.setStyleSheet(f"color:{MUTE};font-size:11.5px")
        self.star_note.setWordWrap(True)
        cv.addWidget(self.title)
        ticks = QHBoxLayout()
        ticks.setSpacing(18)
        ticks.addWidget(self.star)
        ticks.addWidget(self.cloud_box)
        ticks.addStretch(1)
        cv.addLayout(ticks)
        cv.addWidget(self.star_note)
        cv.addWidget(self.facts)
        cv.addStretch(1)
        cv.addWidget(keys)
        wrap = QVBoxLayout()
        wrap.setContentsMargins(0, 12, 0, 12)
        wrap.addWidget(card)
        h.addLayout(wrap)
        return main

    # ---- data

    def reload(self):
        self.results = sorted(load_results(), key=lambda r: r["datetime"], reverse=True)
        link_passes(self.results)
        mark_clouds(self.results)
        labels = compelling.load_labels()
        for r in self.results:  # your label if there is one, the rules otherwise
            for f in r["finds"]:
                f["_why"] = compelling.effective(r, f, labels)
                f["_mark"] = compelling.label_for(r, f, labels)
        # The same object can be found twice: in two search areas, or in two overlapping
        # tiles of one pass. Keep the first and drop the repeats.
        seen: dict[str, list] = {}
        for r in self.results:
            kept = seen.setdefault(pass_key(r["datetime"], r["scene"]), [])
            uniq = []
            for f in r["finds"]:
                if any(abs(f["lat"] - a) < 0.002 and abs(f["lon"] - b) < 0.002 for a, b in kept):
                    continue
                kept.append((f["lat"], f["lon"]))
                uniq.append(f)
            r["finds"] = uniq
        by_date: dict[str, dict] = {}
        for sc in search.load().values():
            by_date.setdefault(pass_key(sc["datetime"], sc["id"]), {})[sc["id"]] = sc
        self.dates = {d: list(v.values()) for d, v in sorted(by_date.items())}
        self.map.set_kept(store.load_kept())
        self.fill_when()
        ks = self.passes()
        if getattr(self, "date", None) not in ks:
            self.date = ks[-1] if ks else None
        self.refill()

    # ---- when and where

    def fill_when(self):
        """Fill the When and Where boxes, keeping what is chosen where it still exists. Each
        box lists only what has scenes, so an empty combination cannot be picked."""
        import calendar
        from collections import Counter
        y, m, d, d2, t = (b.currentData() for b in (self.year, self.month, self.day, self.day_to, self.tile))
        keys = list(self.dates)

        def fill(box, items, want, enabled=True):
            box.blockSignals(True)
            box.clear()
            for text, data in items:
                box.addItem(text, data)
            box.setCurrentIndex(max(box.findData(want), 0))
            box.setEnabled(enabled and len(items) > 1)
            box.blockSignals(False)
            return box.currentData()

        y = fill(self.year, [("All years", None)] + [(v, v) for v in sorted({k[:4] for k in keys})], y)
        months = sorted({k[5:7] for k in keys if k[:4] == y}) if y else []
        m = fill(self.month, [("All months", None)] + [(calendar.month_name[int(v)], v) for v in months], m, bool(y))
        days = [k for k in keys if y and m and k[:7] == f"{y}-{m}"]
        per_day = Counter(k[:10] for k in days)
        d = fill(self.day, [("All days", None)] + [
            (f"{int(k[8:10])}" + (f"  ·  {k[11:]}" if per_day[k[:10]] > 1 else ""), k) for k in days], d, bool(m))
        later = sorted({k[:10] for k in days if d and k[:10] > d[:10]})
        fill(self.day_to, [("to…", None)] + [(f"to {int(v[8:10])}", v) for v in later], d2, bool(d))
        # tiles with scenes in those days, with what the search made of each
        ks = set(self.passes(tile=False))
        finds, searched, listed = Counter(), set(), set()
        for k in ks:
            listed |= {sc["id"].split("_")[1] for sc in self.dates[k]}
        for r in self.results:
            if pass_key(r["datetime"], r["scene"]) in ks:
                name = r["scene"].split("_")[1]
                if not r.get("skipped_for_cloud"):
                    searched.add(name)
                finds[name] += sum(self.shown(f) for f in r["finds"]) if hasattr(self, "clouds") else len(r["finds"])
        items = [(f"All tiles  ({len(listed)})", None)]
        for name in sorted(listed):
            note = (f"{finds[name]} find{'s' * (finds[name] != 1)}" if finds[name] else
                    "searched, no finds" if name in searched else "not searched")
            items.append((f"{name}  ({note})", name))
        fill(self.tile, items, t)

    def passes(self, tile: bool = True) -> list[str]:
        """The passes in the chosen days (and, unless told otherwise, over the chosen tile),
        oldest first."""
        y, m, d, d2, t = (b.currentData() for b in (self.year, self.month, self.day, self.day_to, self.tile))
        ks = [k for k in self.dates if (not y or k[:4] == y) and (not m or k[5:7] == m)]
        if d and d2:
            ks = [k for k in ks if d[:10] <= k[:10] <= d2]
        elif d:
            ks = [k for k in ks if k == d]
        if tile and t:
            ks = [k for k in ks if any(sc["id"].split("_")[1] == t for sc in self.dates[k])]
        return ks

    def in_view(self, r) -> bool:
        t = self.tile.currentData()
        return pass_key(r["datetime"], r["scene"]) in self._passes and (not t or r["scene"].split("_")[1] == t)

    def pick_when(self, level):
        """A When or Where box was changed by hand. Narrower boxes go back to "all"."""
        lower = {"year": (self.month, self.day, self.day_to), "month": (self.day, self.day_to),
                 "day": (self.day_to,)}.get(level, ())
        for box in lower:
            box.setCurrentIndex(0)
        self.fill_when()
        ks = self.passes()
        if self.date not in ks:
            self.date = ks[-1] if ks else None
        self.refill()
        if not self.rows and self.date:  # nothing to jump to: show what was searched there
            looked = sorted(pass_key(r["datetime"], r["scene"]) for r in self.results if self.in_view(r))
            if looked and self.date not in looked:
                self.date = looked[-1]  # the newest pass that was searched here
                self.show_date()
            boxes = [corners(r) for r in self.results if self.in_view(r) and r.get("window")
                     and pass_key(r["datetime"], r["scene"]) == self.date]
            if boxes:
                lats, lons = [p[0] for b in boxes for p in b], [p[1] for b in boxes for p in b]
                self.map.fit((min(lons), min(lats), max(lons), max(lats)))
        self.map.setFocus()

    def pick_date(self, key):
        """Show one pass: set the When boxes to it."""
        if key not in self.dates:
            return
        for box, value in ((self.year, key[:4]), (self.month, key[5:7]), (self.day, key)):
            box.setCurrentIndex(max(box.findData(value), 0))
            self.fill_when()
        self.day_to.setCurrentIndex(0)
        self.tile.setCurrentIndex(0)
        self.pick_when("to")

    def set_match(self, key):
        self.match_mode = key
        for k, b in self.match.items():
            b.setChecked(k == key)
        self.refill()

    def refill(self):
        self._passes = set(self.passes())
        lo = self.speed.value()
        self.speed_lab.setText(f"APPARENT SPEED  ·  {lo} m/s AND UP" if lo else "APPARENT SPEED  ·  ANY")
        need = 4 if self.b4.isChecked() else 3
        def match_ok(f):
            m = bool((f.get("aircraft") or {}).get("match"))
            return self.match_mode == "all" or m == (self.match_mode == "matched")
        kind = self.kind.currentData()
        self.rows = [(r, f) for r in self.results if self.in_view(r)
                     for f in r["finds"] if f["bands"] >= need and f["speed"] >= lo and match_ok(f)
                     and (kind == "all" or kind in self.tags(f)) and self.shown(f)]
        self.rows.sort(key=lambda rf: -rf[1]["score"])
        self.list.blockSignals(True)
        self.list.clear()
        for r, f in self.rows:
            it = QListWidgetItem(self.item_text(r, f))
            self.list.addItem(it)
        if not self.rows:  # say why the list is empty
            looked = [r for r in self.results if self.in_view(r)]
            note = QListWidgetItem(
                "Nothing has been searched here in these days." if not looked else
                "Too cloudy to search here in these days." if all(r.get("skipped_for_cloud") for r in looked) else
                "Searched, no finds." if not any(r["finds"] for r in looked) else
                "No finds pass the filters above.")
            note.setFlags(Qt.NoItemFlags)
            self.list.addItem(note)
        self.list.blockSignals(False)
        total = sum(len(r["finds"]) for r in self.results)
        skipped = sum(bool(r.get("skipped_for_cloud")) for r in self.results)
        self.count.setText(f"Sentinel-2 colour-copy finder, off Virginia Beach.\n"
                           f"{len(self.rows)} of {total} finds shown, from "
                           f"{len(self.results) - skipped} scanned scenes"
                           + (f" ({skipped} more skipped for cloud)." if skipped else "."))
        hidden = sum(bool(f.get("cloud")) for r in self.results for f in r["finds"])
        self.clouds.setText(f"Show cloud ({hidden} find{'s' * (hidden != 1)} that look like cloud)")
        if self.rows:
            self.list.setCurrentRow(0)
        else:
            self.show_find(-1)

    def shown(self, f) -> bool:
        """Cloud is hidden unless asked for, by the tick box or the Kind filter."""
        return not f.get("cloud") or self.clouds.isChecked() or self.kind.currentData() == "cloud"

    def item_text(self, r, f) -> str:
        speeds = None if motion.matched(f) else motion.speed_range(f)
        if speeds:  # height unknown, so the real speed and heading are a range
            return (f"{self.label(f)}\n{r['datetime'][:10]}  ·  {speeds[0]:.0f} to {speeds[1]:.0f} m/s"
                    f"  ·  {from_home(f['lat'], f['lon']).split(' of ')[0]}")
        return (f"{self.label(f)}\n{r['datetime'][:10]}  ·  {f['speed']:.0f} m/s on "
                f"{self.heading(f)}  ·  {from_home(f['lat'], f['lon']).split(' of ')[0]}")

    def heading(self, f) -> str:
        if f.get("heading_certain", False):
            return f"{f['heading']:.0f}°"
        return f"{f['heading']:.0f}° or {(f['heading'] + 180) % 360:.0f}°"

    def by_height(self, f) -> str:
        """Speed and heading at each height it could have been at, as a small table."""
        sure = f.get("heading_certain", False)
        rows, other = motion.by_height(f), motion.by_height(f, other_strip=True)

        def way(v):
            return ("any heading" if v["heading"] is None else
                    f"{v['heading']:.0f}° <span style='color:{MUTE}'>± {v['heading_error']}°</span>")
        lines = []
        for v, o in zip(rows, other):
            name = f"{v['height_ft']:,} ft" if v["height_ft"] else "ground"
            text = f"{v['speed_m_s']:.0f} m/s, {way(v)}"
            if not sure:  # on the other strip the line through the copies runs the other way
                text += f"<br>or {o['speed_m_s']:.0f} m/s, {way(o)}"
            lines.append(f"<tr><td style='color:{DIM}'>{name}&nbsp;&nbsp;</td><td>{text}</td></tr>")
        return "<table cellspacing=0 cellpadding=1>" + "".join(lines) + "</table>"

    HOT = 2.0  # heat band this many times brighter than red; matched aircraft run 0.3 to 0.9

    def tags(self, f) -> dict[str, str]:
        """What stands out about a find: key for the Kind filter, words for the list."""
        t = {}
        matched = bool((f.get("aircraft") or {}).get("match"))
        if f.get("curved") or (f.get("track6") or {}).get("curved"):
            t["curved"] = "curved track"
        if f.get("cloud"):
            t["cloud"] = "cloud, marked by you" if f["cloud"].get("by_hand") else "cloud, most likely"
        elif (f.get("wind") or {}).get("drifting"):
            t["still"] = "drifts with the wind"
        elif f.get("hover") and not matched:
            t["still"] = "along the track only"
        heat = max((v.get("vs_red") or 0 for v in (f.get("heat") or {}).values()), default=0)
        if heat >= self.HOT:
            t["hot"] = "hot"
        if f.get("other_pass"):
            t["twice"] = "seen twice"
        if compelling.on_surface(f):
            t["ship"] = "looks like a ship"
        if f.get("_why"):
            t = {"compelling": "compelling", **t}
        return t

    def label(self, f) -> str:
        m = (f.get("aircraft") or {}).get("match")
        extra = "".join(f" · {w}" for w in self.tags(f).values())
        if m:
            return (" ".join(x for x in (m.get("callsign"), m.get("type_code")) if x) or m["hex"]) + extra
        return ("Not checked" if "error" in (f.get("aircraft") or {"error": 1}) else "Unidentified") + extra

    def show_date(self):
        """Draw the map: the picture of one pass (`self.date`), with the finds and searched
        tiles of every pass in the chosen days. Those of other passes are drawn faint."""
        d = self.date
        self._passes = set(self.passes())
        scenes = self.dates.get(d, []) if d else []
        view = [r for r in self.results if self.in_view(r)]
        res = [r for r in view if pass_key(r["datetime"], r["scene"]) == d]
        cur = self.rows[self.list.currentRow()] if 0 <= self.list.currentRow() < len(self.rows) else None
        self.map.set_finds([{"key": r["key"], "n": f["n"], "lat": f["lat"], "lon": f["lon"],
                             "selected": bool(cur and cur[0] is r and cur[1] is f),
                             "other": pass_key(r["datetime"], r["scene"]) != d}
                            for r in view for f in r["finds"] if self.shown(f)])
        if not d:
            self.map.set_regions([])
            self.map.set_date(None, [], "Use Get more scenes, on the left")
            return
        times = sorted({s["datetime"][11:16] for s in scenes})
        n = sum(self.shown(f) for r in res for f in r["finds"])
        hidden = sum(len(r["finds"]) for r in res) - n
        skipped = sum(bool(r.get("skipped_for_cloud")) for r in res)
        ks = sorted(self._passes)
        every = sum(self.shown(f) for r in view for f in r["finds"])
        cap = (f"{times[0]} UTC · {n} find{'s' * (n != 1)} on this pass"
               + (f" · {hidden} cloud hidden" if hidden else "")
               + (f" · {skipped} tile{'s' * (skipped != 1)} too cloudy" if skipped else "")
               + (f" · pass {ks.index(d) + 1} of the {len(ks)} chosen"
                  f" ({every - n} find{'s' * (every - n != 1)} on the others, drawn faint)"
                  if len(ks) > 1 and d in ks else ""))
        # What was searched, to outline on the map.
        done = {r["key"].split("__land")[0].split("__sea")[0] for r in res}
        t = self.tile.currentData()
        listed = {f"{sc['id']}__{sc['aoi']}" for sc in search.load().values()
                  if pass_key(sc["datetime"], sc["id"]) == d and (not t or sc["id"].split("_")[1] == t)}
        waiting = len(listed - done)
        self.map.set_regions(
            [{"corners": corners(r), "skipped": bool(r.get("skipped_for_cloud")),
              "cloud": r.get("window_cloud", 0), "other": pass_key(r["datetime"], r["scene"]) != d}
             for r in view if r.get("window")],
            f"Outlined in green: searched ({len(res) - skipped})"
            + (f" · dashed orange: too cloudy ({skipped})" if skipped else "")
            + (f" · no outline: not searched yet ({waiting})" if waiting else "")
            + self.kept_note(d))
        if d != self.map.date or scenes != self.map.scenes:
            self.map.set_date(d, scenes, cap)
        else:
            self.map.caption = cap
            self.map.update()

    def kept_note(self, d) -> str:
        """For a pass ticked Keep: how many of its scenes have their scan pictures saved."""
        if d not in self.map.kept:
            return ""
        files = [cache_file(sc) for sc in search.load().values()
                 if pass_key(sc["datetime"], sc["id"]) == d]
        return f" · kept: {sum(f.exists() for f in files)} of {len(files)} scan pictures saved"

    def keep_pass(self, key, on):
        """Keep was ticked or unticked for a pass. Ticking fetches its scan pictures."""
        store.set_kept(key, on)
        self.map.set_kept(store.load_kept())
        if on:
            self.log.appendPlainText(f"Keeping the pass of {key}…")
            self.queue.append(["keep", "--pass", key])
            if self.proc is None:
                self.go.setEnabled(False)
                self.go.setText("Working…")
                self._next()
        else:
            self.log.appendPlainText(f"{key} no longer marked to keep. Nothing was deleted.")
        self.show_date()

    def name_area(self, bbox):
        """A box was dragged on the map: ask what to call it and save it as a search area."""
        w, s, e, n = bbox
        km_h = (n - s) * 111.0
        km_w = (e - w) * 111.0 * np.cos(np.radians((n + s) / 2))
        if min(km_w, km_h) < 5:
            QMessageBox.information(self, "New search area", "That box is under 5 km across, "
                                    "too small to search. Zoom in and draw it again.")
            return
        text = ""
        while True:
            text, ok = QInputDialog.getText(
                self, "New search area",
                f"About {km_w:.0f} km wide and {km_h:.0f} km tall.\n"
                "Name for this area (letters, numbers and hyphens):", text=text)
            if not ok:
                return
            try:
                name = config.add_area(text, bbox)
                break
            except ValueError as err:
                QMessageBox.warning(self, "New search area", str(err))
        self.area.addItem(name)
        self.area.setCurrentText(name)
        self.map.update()
        self.log.appendPlainText(f"New search area {name}: {km_w:.0f} × {km_h:.0f} km. Set the "
                                 "dates and press Find and scan to search it.")

    def step_date(self, step):
        ds = self.passes()  # , and . step through the passes of the chosen days
        if not ds:
            return
        i = ds.index(self.date) if self.date in ds else len(ds) - 1
        self.date = ds[max(0, min(len(ds) - 1, i + step))]
        self.show_date()

    def show_find(self, i):
        if i < 0 or i >= len(self.rows):
            for p in (self.cap, self.reb, *self.mono.values()):
                p.marks, p.arrow, p.fan = [], None, []
                p.set(None)
            self.title.setText("No finds to show")
            self.star.setEnabled(False)
            self.star.setChecked(False)
            self.cloud_box.setEnabled(False)
            self.cloud_box.setChecked(False)
            self.star_note.setText("")
            self.facts.setText("")
            self.map.set_frame(None)
            self.show_date()
            return
        r, f = self.rows[i]
        z = np.load(store.find_file(r, f["n"]))
        crops = {b: z[b].astype(np.float32) for b in BANDS}
        offs = {b: tuple(z["offsets"][k]) for k, b in enumerate(BANDS)}
        self._crops = crops
        self._heat = compelling.heat_layers(r, f, z["origin"], crops["blue"].shape[0])
        self.redraw_captured()
        half = crops["blue"].shape[0] // 2
        self.cap.arrow = (half + offs["blue"][1], half + offs["blue"][0], f["heading"])
        self.cap.fan = [] if motion.matched(f) else [
            v["heading"] for v in motion.by_height(f)[1:] if v["heading"] is not None]
        self.reb.set(render.rebuilt(crops, offs, zoom=6))
        for b in BANDS:
            self.mono[b].set(render.mono(crops, b))
        t = r["datetime"]
        air = f.get("aircraft") or {}
        m = air.get("match")
        self.title.setText(self.label(f))
        rows = [("When", f"{t[:10]} {t[11:19]} UTC"
                         + (f"<br>searched {r['_day']}" if r.get("_day") else "")),
                ("Where", f"{f['lat']:.5f}, {f['lon']:.5f}<br>{from_home(f['lat'], f['lon'])}")]
        if m:
            rows += [
                ("Aircraft", " ".join(x for x in (m.get("maker"), m.get("type")) if x) or "type unknown"),
                ("Flight", f"{m.get('callsign') or '?'} · {m.get('registration') or m['hex']}"
                           + (f"<br>{m['owner']}" if m.get("owner") else "")),
                ("Tracked", f"{m['alt_ft']:,} ft, {m['speed_m_s']:.0f} m/s ({m['speed_m_s'] * 1.944:.0f} kt)"
                            + (f" on {m['track_deg']:.0f}°" if m.get("track_deg") is not None else "")
                            + f"<br>{m['km']:.1f} km from the find"),
            ]
        elif "error" in air:
            rows.append(("Aircraft", "flight tracking not checked"))
        elif air:
            near = air.get("nearest_known_km")
            rows.append(("Aircraft", "none broadcasting here<br>"
                         + (f"nearest tracked one {near:.0f} km away<br>" if near is not None else "")
                         + f"{air.get('known_within_150km', 0)} tracked within 150 km"))
        why = f.get("_why") or {}
        self.star.setEnabled(True)
        self.star.setChecked(bool(why))
        self.cloud_box.setEnabled(True)
        self.cloud_box.setChecked(bool(f.get("cloud")))
        auto = compelling.reasons(f)
        self.star_note.setText(
            ("; ".join(f"{k}: {v}" for k, v in why.items()) if why else "")
            + {True: "  (ticked by you)" if not auto else "",
               False: "unticked by you" + (f"; the rules said {', '.join(auto)}" if auto else ""),
               None: "" if why else "not flagged by the rules"}[f.get("_mark")])
        strip = f.get("strip")
        check = f.get("height_check")
        if check:
            rows.append(("Height", f"{check['from_copies_ft']:,.0f} ft worked out from the copies"
                                   f"<br>{check['reported_ft']:,} ft reported by the aircraft"))
        t6 = f.get("track6") or {}
        if f.get("curved"):
            rows.append(("Track", f"<b>curved</b>: misses a straight line by {f['line_resid'] * 10:.0f} m,"
                                  f"<br>a bend of about {f['accel']:.0f} m/s² ({f['accel'] / 9.81:.0f} g), apparent"))
        elif t6.get("curved"):
            rows.append(("Track", f"<b>curved</b> over {t6['seconds']} s: the heat copies land"
                                  f" {t6['worst_heat_off_m']:.0f} m off a straight track,"
                                  f"<br>a bend of about {t6['bend_m_s2']:.0f} m/s² ({t6['bend_m_s2'] / 9.81:.1f} g)"))
        elif "bend_m_s2" in t6:
            rows.append(("Track", f"straight over {t6['seconds']} s, {t6['copies']} copies;"
                                  f" bend {t6['bend_m_s2']:.0f} m/s² at most"
                                  + ("<br>one heat copy is off the line and looks like a neighbour"
                                     if t6.get("heat_doubtful") else "")))
        elif f.get("accel"):
            rows.append(("Track", f"straight; bend {f['accel']:.0f} m/s² at most"))
        wind, hover = f.get("wind"), f.get("hover")
        if wind and wind["drifting"]:
            rows.append(("Wind", f"<b>fits drifting with the wind</b> at {wind['height_ft']:,.0f} ft"
                                 f"<br>wind there {wind['wind_m_s']:.0f} m/s from {wind['wind_from_deg']}°,"
                                 f" off by {wind['mismatch_m_s']:.0f} m/s<br>cloud, contrail or balloon"))
        elif wind:
            rows.append(("Wind", f"not drifting: closest fit is off by {wind['mismatch_m_s']:.0f} m/s"))
        if f.get("cloud"):
            rows.append(("Cloud", ("<b>cloud</b><br>" if f["cloud"].get("by_hand") else "<b>most likely cloud</b><br>")
                         + "<br>".join(f["cloud"]["signs"])))
        elif f.get("_cloud_mark") is False:
            rows.append(("Cloud", "not cloud, marked by you"
                         + ("<br>the rule said: " + "; ".join(f["_cloud_rule"]) if f.get("_cloud_rule") else "")))
        if hover and not m:
            rows.append(("Along track", f"copies offset straight along the satellite's track."
                                        f"<br>Standing still at {hover['height_ft']:,.0f} ft, or flying"
                                        f" along the track"))
        heat = f.get("heat")
        if heat:
            rows.append(("Infrared", "<br>".join(
                f"{'1.6' if k == 'swir16' else '2.2'} µm: "
                + ("not seen" if v.get("found") is False else f"{v['sigma']:.0f}σ")
                + (f", {v['vs_red']:.1f} × its red" if v.get("vs_red") is not None else "")
                + (f", {v['off_m']:.0f} m off the track" if v.get("off_m") is not None else "")
                for k, v in heat.items())
                + ("<br><b>hot</b>: matched aircraft run 0.3 to 0.9" if "hot" in self.tags(f) else "")))
        op = f.get("other_pass")
        if op:
            rows.append(("Other pass", f"something {op['km_off']:.0f} km from where it would be"
                                       f"<br>{abs(op['minutes']):.0f} min {'later' if op['minutes'] > 0 else 'earlier'}"
                                       f" ({op['satellite']})"))
        ranged = not m and bool(motion.by_height(f))
        if ranged:
            rows.append(("If it was at", self.by_height(f)))
        rows += [
            ("As measured" if ranged else "Speed", f"<span style='color:{HOT};font-size:17px;font-weight:650'>{f['speed']:.0f} m/s</span>"
                      f" &nbsp;({f['speed'] * 1.944:.0f} kt)<br>heading {self.heading(f)}, "
                      + ("right only if it was near the ground" if ranged else "measured from the copies")),
            ("Sensor strip", (f"{strip['number']} of 12, {'blue' if strip['blue_first'] else 'red'} recorded first"
                              + ("" if strip["certain"] else
                                 "<br>its copies fall on two strips: heading may be reversed"
                                 if strip.get("by_copy") else
                                 "<br>near a strip edge: heading may be reversed"))
                             if strip else "not worked out: heading may be reversed"),
            ("Copies", f"{f['bands']} of 4 bands, {f['span'] * 10:.0f} m end to end"
                       + (" (far search)" if f.get("far") else "")
                       + (" (rough-sea search)" if f.get("clutter") else "")
                       + (" (ground-subtraction search)" if f.get("subtracted") else "")
                       + ("<br>darker than the ground: most likely a shadow" if f.get("dark") else "")),
            ("Line fit", f"{f['resid'] * 10:.0f} m off a straight line"),
            ("Overlay", f"{f.get('overlay', 0):.2f} match once rebuilt "
                        f"({f.get('overlay_before', 0):.2f} as captured)"),
            ("Sea noise", f"{f.get('noise', 1):.1f} × the scene's usual"),
            ("Brightness", ", ".join(f"{b[0].upper()} {f['blobs'][b]['peak']:.0f}σ"
                                     for b in BANDS if b in f["blobs"])),
        ]
        self.facts.setText("<table cellspacing=4>" + "".join(
            f"<tr><td style='color:{MUTE}' valign=top>{k}&nbsp;&nbsp;</td><td>{v}</td></tr>"
            for k, v in rows)
            + f"</table><p style='color:{MUTE};font-size:11.5px'>Measured speed is apparent: "
              f"real speed and height both stretch the copies apart.</p>")
        # frame on the map: where the 800 m crop sits, with the rebuilt object inside
        frame = None
        win = r.get("window", {})
        if "transform" in win:
            T = win["transform"]
            to_ll = Transformer.from_crs(win["crs"], "EPSG:4326", always_xy=True)
            r0, c0 = (int(v) for v in z["origin"])

            def ll(row, col):
                lon, lat = to_ll.transform(T[2] + T[0] * col, T[5] + T[4] * row)
                return lat, lon
            frame = {"nw": ll(r0, c0), "se": ll(r0 + 2 * half, c0 + 2 * half), "metres": 20 * half,
                     "rebuilt": qimage(render.natural(crops, offs)),
                     "captured": qimage(render.natural(crops))}
        self.map.set_frame(frame)
        self.date = pass_key(t, r["scene"])
        self.show_date()
        self.map.go_to(f["lat"], f["lon"], max(self.map.z, 13) if self._zoom_on_pick else None)
        self.cap.update()

    def mark(self, ticked: bool):
        """You ticked or unticked Compelling: save the label and update the folder."""
        row = self.list.currentRow()
        if not 0 <= row < len(self.rows):
            return
        r, f = self.rows[row]
        # a label that only repeats what the rules say is not kept as an override
        auto = bool(compelling.reasons(f))
        compelling.set_label(r, f, None if ticked == auto and f.get("_mark") is not None else ticked)
        f["_mark"] = compelling.label_for(r, f)
        f["_why"] = compelling.effective(r, f)
        if f["_why"]:
            compelling.write_folder(r, f, f["_why"])
        else:
            compelling.unselect(r, f)
        self.list.item(row).setText(self.item_text(r, f))
        self._zoom_on_pick = False
        self.show_find(row)
        self._zoom_on_pick = True

    def mark_cloud(self, ticked: bool):
        """You ticked or unticked Cloud: save the label, which wins over the rule."""
        row = self.list.currentRow()
        if not 0 <= row < len(self.rows):
            return
        r, f = self.rows[row]
        # a label that only repeats what the rule says is not kept as an override
        auto = bool(f.get("_cloud_rule"))
        set_cloud_label(r, f, None if ticked == auto and f.get("_cloud_mark") is not None else ticked)
        mark_clouds(self.results)
        f["_why"] = compelling.effective(r, f)  # cloud is not compelling unless you ticked that too
        if f["_why"]:
            compelling.write_folder(r, f, f["_why"])
        else:
            compelling.unselect(r, f)
        if self.shown(f):
            self.list.item(row).setText(self.item_text(r, f))
            self._zoom_on_pick = False
            self.show_find(row)
            self._zoom_on_pick = True
        else:  # now hidden as cloud: move on to the next find in the list
            self._zoom_on_pick = False
            self.refill()
            if self.rows:
                self.list.setCurrentRow(min(row, len(self.rows) - 1))
            self._zoom_on_pick = True

    def redraw_captured(self):
        if getattr(self, "_crops", None) is not None:
            self.cap.set(render.captured(self._crops, nir=self.nir_btn.isChecked(),
                                         heat=self._heat if self.heat_btn.isChecked() else None))

    def pick_on_map(self, key, n):
        for i, (r, f) in enumerate(self.rows):
            if r["key"] == key and f["n"] == n:
                self._zoom_on_pick = False
                self.list.setCurrentRow(i)
                self._zoom_on_pick = True
                return

    # ---- fetching

    def fetch(self):
        aoi = self.area.currentText()
        self.queue = [
            ["search", "--aoi", aoi, "--start", self.d0.date().toString("yyyy-MM-dd"),
             "--end", self.d1.date().toString("yyyy-MM-dd"), "--max-cloud", str(self.cloud.value())],
            ["scan", "--aoi", aoi, "--land" if self.land.isChecked() else "--sea"],  # raw pixels are not kept; only crops around finds
        ]
        self.log.clear()
        self.go.setEnabled(False)
        self.go.setText("Working…")
        self._next()

    def _next(self, *_):
        if self.proc is not None:
            if self.job == "keep":  # nothing new to list: stay on the pass being looked at
                self.show_date()
            else:
                self.reload()
        if not self.queue:
            self.proc = None
            self.go.setEnabled(True)
            self.go.setText("Find and scan")
            return
        args = self.queue.pop(0)
        self.job = args[0]
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._out)
        self.proc.finished.connect(self._next)
        self.proc.start(sys.executable, ["-u", "-m", "spx", *args])

    def _out(self):
        text = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()
        if text:
            self.log.appendPlainText(text)
            if "finds" in text:
                self.reload_keep()
            elif "kept" in text:
                self.show_date()

    def reload_keep(self):
        row = self.list.currentRow()
        cur = self.rows[row] if 0 <= row < len(self.rows) else None
        self.reload()
        if cur:
            for i, (r, f) in enumerate(self.rows):
                if r["key"] == cur[0]["key"] and f["n"] == cur[1]["n"]:
                    self.list.setCurrentRow(i)
                    break


def run(snapshot: str | None = None) -> None:
    app = QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    app.setDesktopFileName("parallax")
    w = Window()
    w.show()
    if snapshot:
        state = {"n": 0}

        def snap():
            state["n"] += 1
            if state["n"] < 3 or (not w.map.idle() and state["n"] < 120):
                return
            timer.stop()
            w.grab().save(snapshot)
            app.quit()
        timer = QTimer()
        timer.timeout.connect(snap)
        timer.start(500)
    sys.exit(app.exec())
