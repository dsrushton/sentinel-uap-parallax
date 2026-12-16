"""The map: Sentinel-2 true colour for one date over a street map, with the finds on it.

Drag to move, wheel to zoom. Arrow keys jump most of a screen in that direction, so you can
walk across the sea one screen at a time. + and - zoom. , and . step to the pass before
and after. Home goes back to the search area. F, or a click inside the selected find's frame,
switches what the frame shows: the rebuilt object or the picture as captured. B hides the
imagery.

"Draw a new search area", on the left, turns the next drag into a box: let go, give it a name,
and it is saved as an area to search.

"Keep", beside the day, marks an important pass: its full scan pictures are then saved.

The year, month and day boxes at the top left pick the pass to show. They list only the days
that have scenes. What was searched on that pass is outlined: green where the search ran,
dashed orange where it was skipped for cloud. A picture with no outline was listed but not
searched.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
from collections import Counter, OrderedDict

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QCheckBox, QComboBox, QWidget

from . import tiles
from .config import AOIS

BG, PANEL, LINE = "#0f1011", "#1c1d20", "#34363c"
FG, DIM, MUTE, HOT, ACC = "#ecebe7", "#a3a39b", "#74756f", "#d95926", "#3987e5"
DONE = "#4fb477"  # outline of a searched tile

# Places for bearings. name, lat, lon, smallest zoom at which the label is drawn.
PLACES = [
    ("Virginia Beach", 36.853, -75.978, 7),
    ("Norfolk", 36.851, -76.286, 8),
    ("Cape Henry", 36.926, -76.007, 10),
    ("NAS Oceana", 36.821, -76.033, 10),
    ("Cape Charles", 37.123, -75.971, 9),
    ("Chesapeake Bay", 37.25, -76.15, 8),
    ("Sandbridge", 36.72, -75.94, 11),
    ("Corolla", 36.377, -75.831, 9),
    ("Kitty Hawk", 36.065, -75.706, 8),
    ("Chincoteague", 37.933, -75.379, 8),
    ("W-72 training area", 36.6, -75.1, 7),
]
HOME = ("Virginia Beach oceanfront", 36.853, -75.978)
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def from_home(lat: float, lon: float) -> str:
    dn = (lat - HOME[1]) * 111.0
    de = (lon - HOME[2]) * 111.0 * math.cos(math.radians(lat))
    d = math.hypot(dn, de)
    if d < 1:
        return f"at {HOME[0]}"
    b = COMPASS[int((math.degrees(math.atan2(de, dn)) % 360 + 11.25) // 22.5) % 16]
    return f"{d:.0f} km {b} of {HOME[0]}"


def to_qimage(img) -> QImage:
    a = np.ascontiguousarray(np.asarray(img.convert("RGBA")))
    return QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format_RGBA8888).copy()


class _Bus(QObject):
    done = Signal(object, object)  # key, QImage or None


class _Job(QRunnable):
    def __init__(self, bus, key, fn):
        super().__init__()
        self.bus, self.key, self.fn = bus, key, fn

    def run(self):
        try:
            img = self.fn()
            self.bus.done.emit(self.key, to_qimage(img) if img is not None else None)
        except Exception:
            self.bus.done.emit(self.key, None)


class MapView(QWidget):
    findClicked = Signal(str, int)  # scene key, find number
    dateStep = Signal(int)  # -1 or +1
    datePicked = Signal(str)  # a pass, as "2026-12-12 S2C"
    keepToggled = Signal(str, bool)  # a pass, and whether to keep its scan pictures
    areaDrawn = Signal(object)  # (west, south, east, north) of a box dragged on the map
    drawingChanged = Signal(bool)
    moved = Signal()

    MIN_Z, MAX_Z = 6, 17

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(300, 220)
        self.z = 9
        self.cx, self.cy = tiles.world_px(-75.6, 36.83, self.z)
        self.date: str | None = None
        self.scenes: list[dict] = []
        self.keys: list[str] = []  # every pass there is, oldest first
        self.regions: list[dict] = []  # dicts with corners [(lat, lon) x4] and skipped
        self.caption2 = ""
        self.pick: dict[str, QComboBox] = {}
        x = 22
        for name, width in (("year", 76), ("month", 118), ("day", 104)):
            c = self.pick[name] = QComboBox(self)
            c.setGeometry(x, 20, width, 26)
            c.setFocusPolicy(Qt.NoFocus)  # the arrow keys stay with the map
            c.setMaxVisibleItems(31)
            c.activated.connect(lambda _=0, name=name: self._picked(name))
            c.hide()
            x += width + 6
        self.kept: set[str] = set()
        self.keep = QCheckBox("Keep", self)
        self.keep.setGeometry(x + 6, 20, 90, 26)
        self.keep.setFocusPolicy(Qt.NoFocus)
        self.keep.setToolTip("Tick for an important day: the full scan pictures of this pass are\n"
                             "downloaded and kept on this computer (about 120 MB a scene).\n"
                             "Unticking removes the mark only. Nothing is deleted.")
        self.keep.clicked.connect(lambda on: self.date and self.keepToggled.emit(self.date, on))
        self.keep.hide()
        self.finds: list[dict] = []  # dicts with key, n, lat, lon, selected
        self.frame: dict | None = None  # corners [(lat, lon) x4 as NW, NE, SE, SW], images
        self.frame_mode = 0  # 0 rebuilt, 1 as captured
        self.show_imagery = True
        self.caption = ""
        self.cursor_ll: tuple[float, float] | None = None
        self._drag = None
        self.drawing = False  # the next drag draws a new search area instead of moving the map
        self._box: tuple[QPointF, QPointF] | None = None
        self._cache: OrderedDict = OrderedDict()
        self._pending: set = set()
        self._bus = _Bus()
        self._bus.done.connect(self._loaded)
        self._s2pool = QThreadPool(self)
        self._s2pool.setMaxThreadCount(8)
        self._osmpool = QThreadPool(self)
        self._osmpool.setMaxThreadCount(2)  # be gentle with the public map server

    # ---- state

    def set_date(self, date: str | None, scenes: list[dict], caption: str = ""):
        if date == self.date and scenes != self.scenes:  # more scenes listed for this pass
            for k in [k for k in self._cache if k[0] == "s2" and k[1] == date]:
                del self._cache[k]
        self.date, self.scenes, self.caption = date, scenes, caption
        self._fill()
        self._s2pool.clear()
        self._pending = {k for k in self._pending if k[0] != "s2"}
        self.update()

    def set_dates(self, keys: list[str]):
        self.keys = sorted(keys)
        self._fill()

    def set_drawing(self, on: bool):
        if on == self.drawing:
            return
        self.drawing, self._box = on, None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.drawingChanged.emit(on)
        self.update()

    def _box_ll(self):
        """The box being dragged, as west, south, east, north."""
        (lat0, lon0), (lat1, lon1) = self._ll(self._box[0]), self._ll(self._box[1])
        return min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1)

    def set_kept(self, kept):
        self.kept = set(kept)
        self.keep.setChecked(self.date in self.kept)

    def set_regions(self, regions: list[dict], caption2: str = ""):
        self.regions, self.caption2 = regions, caption2
        self.update()

    def _fill(self):
        """Set the three boxes to the pass on show, listing only what has scenes."""
        d = self.date
        for c in self.pick.values():
            c.blockSignals(True)
            c.clear()
        if d in self.keys:
            for y in sorted({k[:4] for k in self.keys}):
                self.pick["year"].addItem(y, y)
            for m in sorted({k[5:7] for k in self.keys if k[:4] == d[:4]}):
                self.pick["month"].addItem(calendar.month_name[int(m)], m)
            days = [k for k in self.keys if k[:7] == d[:7]]
            per_day = Counter(k[:10] for k in days)
            for k in days:  # two satellites can pass on one day: then say which
                sat = f"  ·  {k[11:]}" if per_day[k[:10]] > 1 else ""
                self.pick["day"].addItem(f"{int(k[8:10])}{sat}", k)
            for name, value in (("year", d[:4]), ("month", d[5:7]), ("day", d)):
                self.pick[name].setCurrentIndex(self.pick[name].findData(value))
        for c in self.pick.values():
            c.blockSignals(False)
            c.setVisible(c.count() > 0)
        self.keep.setVisible(d in self.keys)
        self.keep.setChecked(d in self.kept)

    def _picked(self, level: str):
        """A box was changed by hand. A new year or month lands on the nearest day it has."""
        cur = self.date
        if level == "day" or not cur:
            key = self.pick["day"].currentData()
        else:
            y = int(self.pick["year"].currentData())
            m = int(self.pick["month"].currentData()) if level == "month" else int(cur[5:7])
            want = dt.date(y, m, min(int(cur[8:10]), 28))
            pool = [k for k in self.keys if int(k[:4]) == y and (level == "year" or int(k[5:7]) == m)]
            key = min(pool, key=lambda k: abs((dt.date.fromisoformat(k[:10]) - want).days), default=None)
        self.setFocus()
        if key and key != cur:
            self.datePicked.emit(key)
        else:
            self._fill()

    def set_finds(self, finds: list[dict]):
        self.finds = finds
        self.update()

    def set_frame(self, frame: dict | None):
        self.frame = frame
        self.update()

    def go_to(self, lat: float, lon: float, z: int | None = None):
        if z is not None:
            self.z = max(self.MIN_Z, min(self.MAX_Z, z))
        self.cx, self.cy = tiles.world_px(lon, lat, self.z)
        self.update()
        self.moved.emit()

    def fit(self, bbox):
        lon0, lat0, lon1, lat1 = bbox
        for z in range(self.MAX_Z, self.MIN_Z - 1, -1):
            x0, y0 = tiles.world_px(lon0, lat1, z)
            x1, y1 = tiles.world_px(lon1, lat0, z)
            if x1 - x0 <= self.width() * 0.9 and y1 - y0 <= self.height() * 0.9:
                break
        self.go_to((lat0 + lat1) / 2, (lon0 + lon1) / 2, z)

    def idle(self) -> bool:
        return not self._pending

    def _zoom(self, dz: int, at: QPointF | None = None):
        z = max(self.MIN_Z, min(self.MAX_Z, self.z + dz))
        if z == self.z:
            return
        at = at or QPointF(self.width() / 2, self.height() / 2)
        wx, wy = self.cx + at.x() - self.width() / 2, self.cy + at.y() - self.height() / 2
        f = 2.0 ** (z - self.z)
        self.cx, self.cy = wx * f - (at.x() - self.width() / 2), wy * f - (at.y() - self.height() / 2)
        self.z = z
        self.update()
        self.moved.emit()

    def _screen(self, lat: float, lon: float) -> QPointF:
        x, y = tiles.world_px(lon, lat, self.z)
        return QPointF(x - self.cx + self.width() / 2, y - self.cy + self.height() / 2)

    def _ll(self, p: QPointF) -> tuple[float, float]:
        lon, lat = tiles.lonlat(self.cx + p.x() - self.width() / 2,
                                self.cy + p.y() - self.height() / 2, self.z)
        return lat, lon

    # ---- tiles

    def _get(self, key, fn, pool):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if key not in self._pending:
            self._pending.add(key)
            pool.start(_Job(self._bus, key, fn))
        return None

    def _loaded(self, key, img):
        self._pending.discard(key)
        self._cache[key] = img if img is not None else False
        while len(self._cache) > 900:
            self._cache.popitem(last=False)
        self.update()

    def _parent(self, kind, z, x, y):
        """A lower-zoom tile already in memory that covers this one, and where in it."""
        for up in range(1, 5):
            pz = z - up
            if pz < 0:
                break
            key = (kind, pz, x >> up, y >> up) if kind == "osm" else (kind, self.date, pz, x >> up, y >> up)
            img = self._cache.get(key)
            if img:
                s = tiles.TILE / 2 ** up
                return img, QRectF((x % 2 ** up) * s, (y % 2 ** up) * s, s, s)
        return None

    # ---- painting

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        w, h, T = self.width(), self.height(), tiles.TILE
        x0, y0 = self.cx - w / 2, self.cy - h / 2
        date, scenes = self.date, self.scenes
        for ty in range(int(y0 // T), int((y0 + h) // T) + 1):
            for tx in range(int(x0 // T), int((x0 + w) // T) + 1):
                dst = QRectF(tx * T - x0, ty * T - y0, T, T)
                z = self.z
                osm = self._get(("osm", z, tx, ty), lambda z=z, tx=tx, ty=ty: tiles.street_tile(z, tx, ty),
                                self._osmpool) if z <= 16 else None
                if osm:
                    p.drawImage(dst, osm)
                elif (par := self._parent("osm", z, tx, ty)):
                    p.drawImage(dst, par[0], par[1])
                if not (self.show_imagery and date):
                    continue
                s2 = self._get(("s2", date, z, tx, ty),
                               lambda z=z, tx=tx, ty=ty: tiles.scene_tile(date, scenes, z, tx, ty),
                               self._s2pool)
                if s2:
                    p.drawImage(dst, s2)
                elif s2 is None and (par := self._parent("s2", z, tx, ty)):
                    p.drawImage(dst, par[0], par[1])
        p.setRenderHint(QPainter.Antialiasing)
        self._paint_areas(p)
        self._paint_regions(p)
        self._paint_frame(p)
        self._paint_finds(p)
        self._paint_places(p)
        self._paint_furniture(p)
        self._paint_drawing(p)

    def _paint_areas(self, p):
        p.setBrush(Qt.NoBrush)
        for name, (lon0, lat0, lon1, lat1) in AOIS.items():
            a, b = self._screen(lat1, lon0), self._screen(lat0, lon1)
            pen = QPen(QColor(ACC), 1, Qt.DashLine)
            p.setPen(pen)
            p.drawRect(QRectF(a, b))
            p.setFont(QFont(self.font().family(), 8))
            p.drawText(a + QPointF(5, 13), f"search area {name}")

    def _paint_regions(self, p):
        """What was searched on this pass: each tile's part of the search area."""
        p.setFont(QFont(self.font().family(), 8))
        for r in sorted(self.regions, key=lambda r: not r["skipped"]):  # searched on top
            pts = [self._screen(lat, lon) for lat, lon in r["corners"]]
            colour = QColor(HOT if r["skipped"] else DONE)
            p.setPen(QPen(colour, 1.5, Qt.DashLine if r["skipped"] else Qt.SolidLine))
            fill = QColor(colour)
            fill.setAlpha(26 if r["skipped"] else 0)
            p.setBrush(fill)
            p.drawPolygon(QPolygonF(pts))
            if r["skipped"] and abs(pts[1].x() - pts[0].x()) > 150:
                self._text(p, pts[3] + QPointF(6, -6), f"too cloudy ({r['cloud']:.0%}), not searched", HOT)

    def _paint_drawing(self, p):
        if not self.drawing:
            return
        p.setFont(QFont(self.font().family(), 10, QFont.DemiBold))
        hint = "Drag a box over the area to search. Esc to cancel."
        if self._box:
            w, s, e, n = self._box_ll()
            km_h = (n - s) * 111.0
            km_w = (e - w) * 111.0 * math.cos(math.radians((n + s) / 2))
            rect = QRectF(self._box[0], self._box[1]).normalized()
            fill = QColor(ACC)
            fill.setAlpha(40)
            p.setBrush(fill)
            p.setPen(QPen(QColor(ACC), 2, Qt.DashLine))
            p.drawRect(rect)
            hint = f"{km_w:.0f} km wide, {km_h:.0f} km tall. Let go to name it."
            self._text(p, rect.topLeft() + QPointF(6, 18), f"{km_w:.0f} × {km_h:.0f} km")
        self._text(p, QPointF(20, 116), hint, ACC)

    def _paint_frame(self, p):
        f = self.frame
        if not f:
            return
        nw, se = self._screen(*f["nw"]), self._screen(*f["se"])
        rect = QRectF(nw, se)
        if rect.width() < 14:
            return
        img = (f["rebuilt"], f["captured"])[self.frame_mode]
        if img is not None and rect.width() >= 40:
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            p.drawImage(rect, img)
        p.setPen(QPen(QColor(HOT), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)
        label = ("rebuilt", "as captured")[self.frame_mode]
        p.setFont(QFont(self.font().family(), 9))
        self._text(p, rect.bottomLeft() + QPointF(0, 16), f"{label} · {f.get('metres', 800)} m · click or F to switch", HOT)

    def _paint_finds(self, p):
        framed = self.frame and QRectF(self._screen(*self.frame["nw"]),
                                       self._screen(*self.frame["se"])).width() >= 40
        for f in sorted(self.finds, key=lambda f: f["selected"]):
            if f["selected"] and framed:
                continue
            c = self._screen(f["lat"], f["lon"])
            p.setPen(QPen(QColor(FG if f["selected"] else HOT), 2))
            p.setBrush(QColor(HOT) if f["selected"] else Qt.NoBrush)
            p.drawEllipse(c, 8 if f["selected"] else 6, 8 if f["selected"] else 6)

    def _text(self, p, pos, text, colour=FG):
        p.setPen(QColor(0, 0, 0, 200))
        p.drawText(pos + QPointF(1, 1), text)
        p.setPen(QColor(colour))
        p.drawText(pos, text)

    def _paint_places(self, p):
        p.setFont(QFont(self.font().family(), 9, QFont.DemiBold))
        for name, lat, lon, zmin in PLACES:
            if self.z < zmin:
                continue
            c = self._screen(lat, lon)
            if not self.rect().adjusted(-80, -20, 80, 20).contains(c.toPoint()):
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(FG))
            p.drawEllipse(c, 2, 2)
            self._text(p, c + QPointF(6, 4), name)

    def _paint_furniture(self, p):
        w, h = self.width(), self.height()
        # date box, as on the CADORS map
        box = QRectF(12, 12, 470, 82)
        p.setPen(QPen(QColor(LINE), 1))
        p.setBrush(QColor(20, 21, 23, 215))
        p.drawRoundedRect(box, 8, 8)
        if not self.pick["day"].count():  # otherwise the three boxes say the date
            p.setPen(QColor(FG))
            p.setFont(QFont(self.font().family(), 15, QFont.DemiBold))
            p.drawText(box.adjusted(12, 6, 0, 0), Qt.AlignLeft | Qt.AlignTop, "No scenes yet")
        p.setPen(QColor(DIM))
        p.setFont(QFont(self.font().family(), 9))
        p.drawText(box.adjusted(12, 0, -8, -26), Qt.AlignLeft | Qt.AlignBottom, self.caption)
        p.drawText(box.adjusted(12, 0, -8, -8), Qt.AlignLeft | Qt.AlignBottom, self.caption2)
        # where the middle of the view is
        lat, lon = self._ll(QPointF(w / 2, h / 2))
        m_px = 156543.03 * math.cos(math.radians(lat)) / 2 ** self.z
        at = self.cursor_ll or (lat, lon)
        line = f"{at[0]:.4f}, {at[1]:.4f}  ·  {from_home(*at)}"
        if self._pending:
            line += f"  ·  loading {len(self._pending)}"
        p.setFont(QFont(self.font().family(), 9))
        self._text(p, QPointF(14, h - 12), line)
        # scale bar
        target = m_px * 140
        nice = min((10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000),
                   key=lambda v: abs(v - target))
        L = nice / m_px
        x1, y1 = w - 16, h - 14
        p.setPen(QPen(QColor(FG), 2))
        p.drawLine(QPointF(x1 - L, y1), QPointF(x1, y1))
        p.drawLine(QPointF(x1 - L, y1 - 4), QPointF(x1 - L, y1))
        p.drawLine(QPointF(x1, y1 - 4), QPointF(x1, y1))
        self._text(p, QPointF(x1 - L, y1 - 8), f"{nice / 1000:g} km" if nice >= 1000 else f"{nice} m")
        self._text(p, QPointF(w - 250, 22), "© OpenStreetMap · Copernicus Sentinel data", MUTE)

    # ---- input

    def wheelEvent(self, e):
        self._zoom(1 if e.angleDelta().y() > 0 else -1, e.position())

    def mousePressEvent(self, e):
        self.setFocus()
        if self.drawing:
            self._box = (e.position(), e.position())
            return self.update()
        self._drag = (e.position(), self.cx, self.cy, False)

    def mouseMoveEvent(self, e):
        self.cursor_ll = self._ll(e.position())
        if self._box:
            self._box = (self._box[0], e.position())
        elif self._drag:
            p0, cx, cy, _ = self._drag
            d = e.position() - p0
            if abs(d.x()) + abs(d.y()) > 3:
                self._drag = (p0, cx, cy, True)
                self.cx, self.cy = cx - d.x(), cy - d.y()
        self.update()

    def mouseReleaseEvent(self, e):
        if self._box:
            d = self._box[1] - self._box[0]
            bbox = self._box_ll() if min(abs(d.x()), abs(d.y())) >= 12 else None
            self.set_drawing(False)  # a stray click draws nothing: press the button again
            if bbox:
                self.areaDrawn.emit(bbox)
            return
        drag, self._drag = self._drag, None
        if drag and drag[3]:
            self.moved.emit()
            return
        best = None
        inside = False  # a click in the selected find's frame switches what it shows
        if self.frame:
            rect = QRectF(self._screen(*self.frame["nw"]), self._screen(*self.frame["se"]))
            inside = rect.width() >= 40 and rect.contains(e.position())
        for f in self.finds:
            if inside and f["selected"]:
                continue
            c = self._screen(f["lat"], f["lon"])
            d = math.hypot(c.x() - e.position().x(), c.y() - e.position().y())
            if d < 16 and (best is None or d < best[0]):
                best = (d, f)
        if best:
            self.findClicked.emit(best[1]["key"], best[1]["n"])
        elif inside:
            self.frame_mode = (self.frame_mode + 1) % 2
            self.update()

    def mouseDoubleClickEvent(self, e):
        self._zoom(1, e.position())

    def leaveEvent(self, _):
        self.cursor_ll = None
        self.update()

    def keyPressEvent(self, e):
        k = e.key()
        step_x, step_y = self.width() * 0.8, self.height() * 0.8
        if k == Qt.Key_Escape and self.drawing:
            return self.set_drawing(False)
        if k == Qt.Key_Left:
            self.cx -= step_x
        elif k == Qt.Key_Right:
            self.cx += step_x
        elif k == Qt.Key_Up:
            self.cy -= step_y
        elif k == Qt.Key_Down:
            self.cy += step_y
        elif k in (Qt.Key_Plus, Qt.Key_Equal):
            return self._zoom(1)
        elif k in (Qt.Key_Minus, Qt.Key_Underscore):
            return self._zoom(-1)
        elif k in (Qt.Key_Comma, Qt.Key_PageUp):
            return self.dateStep.emit(-1)
        elif k in (Qt.Key_Period, Qt.Key_PageDown):
            return self.dateStep.emit(1)
        elif k == Qt.Key_Home:
            return self.fit(next(iter(AOIS.values())))
        elif k == Qt.Key_F:
            self.frame_mode = (self.frame_mode + 1) % 2
        elif k == Qt.Key_B:
            self.show_imagery = not self.show_imagery
        else:
            return super().keyPressEvent(e)
        self.update()
        self.moved.emit()
