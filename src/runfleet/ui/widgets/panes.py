"""Movable borders between panes. Until a border moves, normal Textual sizing applies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from textual import events, on
from textual.actions import SkipAction
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static


def fit_sizes(sizes: list[int], minimum: list[int], space: int) -> list[int]:
    """Scale a saved split to the available cells. Freeze panes that hit their minimum, then
    share the rest proportionally. If the minimums don't fit, the containing page scrolls."""
    out = minimum.copy()
    if space <= sum(minimum):
        return out
    pending = list(range(len(sizes)))
    while pending:
        total = sum(sizes[i] for i in pending)
        small = [i for i in pending if sizes[i] * space < minimum[i] * total]
        if not small:
            # Round cumulative positions so adjacent panes still touch at every terminal size.
            before = weight = 0
            for i in pending:
                weight += sizes[i]
                after = (weight * space + total // 2) // total
                out[i] = after - before
                before = after
            break
        for i in small:
            space -= minimum[i]
            pending.remove(i)
    return out


@dataclass
class _Drag:
    edge: int
    start: int
    space: int
    sizes: list[int]
    minimum: list[int]
    was_custom: bool
    spare: int = 0
    delta: int = 0

    def move(self, delta: int) -> list[int] | None:
        """Take cells from the neighbour first, then the next pane if it is already
        at minimum (e.g. the one-line Host panel between GPUs and Processes)."""
        sizes = self.sizes.copy()
        i = self.edge
        donors = range(i + 1, len(sizes)) if delta > 0 else range(i, -1, -1)
        remaining = abs(delta)
        for source in donors:
            if not remaining:
                break
            amount = min(remaining, max(0, sizes[source] - self.minimum[source]))
            sizes[source] -= amount
            remaining -= amount
        if delta > 0:  # a Steps or GPU tab may have unused space below its last panel
            remaining = max(0, remaining - self.spare)
        moved = delta - remaining if delta > 0 else delta + remaining
        if moved == self.delta:
            return None
        sizes[i if delta > 0 else i + 1] += abs(moved)
        self.delta = moved
        return sizes


class Draggable(VerticalScroll, can_focus=False):
    """Mouse capture shared by widget borders and the Account screen's drawn dividers."""

    FOCUS_ON_CLICK = False
    horizontal = False
    fill = True
    _drag: _Drag | None = None

    @property
    def custom(self) -> bool:
        raise NotImplementedError

    def _edge(self, x: int, y: int) -> int | None:
        raise NotImplementedError

    def _dimensions(self) -> tuple[list[int], list[int]]:
        raise NotImplementedError

    def _apply(self, sizes: list[int]) -> None:
        raise NotImplementedError

    def _space(self) -> int:
        return self.size.width if self.horizontal else self.size.height

    def _save(self, space: int) -> None:
        pass

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button != 1:
            return
        self._finish()
        edge = self._edge(event.screen_x, event.screen_y)
        if edge is None:
            return
        sizes, minimum = self._dimensions()
        start = event.screen_x if self.horizontal else event.screen_y
        self._drag = _Drag(edge, start, self._space(), sizes, minimum, self.custom)
        if not self.fill:
            self._drag.spare = max(0, self.size.height - sum(sizes))
        self.capture_mouse()
        self.screen.clear_selection()
        event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        drag = self._drag
        if drag is None:
            return
        event.stop()
        if not event.button:             # release outside the terminal
            self._finish()
            return
        self.screen.clear_selection()
        self._move(event)

    def _move(self, event: events.MouseEvent) -> None:
        drag = self._drag
        if drag is not None:
            position = event.screen_x if self.horizontal else event.screen_y
            sizes = drag.move(position - drag.start)
            if sizes is not None:
                # Dragging back to the starting line must also restore automatic layout.
                self._apply(sizes if drag.delta or drag.was_custom else [])

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self._drag is not None:
            event.stop()
            self._move(event)             # some terminals coalesce the last motion with release
            self._finish()

    def on_mouse_release(self) -> None:
        self._finish()

    def on_hide(self) -> None:
        self._finish()

    def _finish(self) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if self.app.mouse_captured is self:
            self.release_mouse()
        self.screen.clear_selection()
        if drag.delta:
            self._save(drag.space)


class Split(Draggable):
    """A group of adjacent panels, with no extra row or column for a handle.

    Both sides of a shared border work. Mouse coordinates are relative to the screen, so
    moving a pane under the pointer doesn't affect the next delta. Save only on release.
    """

    class Changed(Message):
        """An owner that fits its columns to a split can redraw them after layout."""

        def __init__(self, group: Split) -> None:
            super().__init__()
            self.group = group

    def __init__(self, *, id: str, minimum: dict[str, int], horizontal: bool = False,
                 fill: bool = True) -> None:
        super().__init__(id=id)
        self.minimum = minimum
        self.horizontal = horizontal
        self.fill = fill
        self._applied: list[int] = []
        self._auto_heights: dict[Widget, int] = {}
        self._key = ""
        self._highlighted: Widget | None = None

    @property
    def panes(self) -> list[Widget]:
        return [w for w in self.children if w.display and w.id in self.minimum]

    @property
    def custom(self) -> bool:
        return bool(self._applied)

    def _limits(self) -> list[int]:
        return [self.minimum[w.id or ""] for w in self.panes]

    def set_auto_height(self, pane: Widget, height: int) -> None:
        """Track the latest row count even when the user has resized a table."""
        self._auto_heights[pane] = height
        if not self.custom:
            pane.styles.height = height

    def _saved(self) -> dict[str, Any]:
        state = getattr(self.app, "ui_state", {}).get("pane_sizes")
        return dict(state) if isinstance(state, dict) else {}

    def configure(self) -> None:
        """Reconcile the visible children, including changes of tab, orientation or host type."""
        key = f"{self.id}/{'x' if self.horizontal else 'y'}/" + "/".join(w.id or "" for w in self.panes)
        # Coordinates from a drag started before a resize belong to the old viewport.
        if self._drag is not None and self._space() != self._drag.space:
            self._finish()
        if key != self._key:
            self._finish()
            self._key = key
            self._apply([])
        if self._drag is not None:
            return
        saved = self._saved().get(key)
        if not isinstance(saved, dict):
            return
        sizes = saved.get("sizes")
        space = self._space()
        limits = self._limits()
        if (space and isinstance(sizes, list) and len(sizes) == len(limits) >= 2
                and all(type(n) is int and 0 < n < 100_000 for n in sizes)):
            # A short page can already scroll before a drag. Keep its full height
            # on refresh and reopen, only rescaling when the viewport changes.
            if not self.horizontal and space == saved.get("space"):
                space = sum(sizes)
            elif not self.fill:
                space = min(space, sum(sizes))
            self._apply(fit_sizes(sizes, limits, space))

    def on_resize(self) -> None:
        self.configure()
        self.post_message(self.Changed(self))

    def reset(self) -> None:
        """Return this group (including its other orientations) to content-based sizing."""
        self._finish()
        saved = self._saved()
        keep = {k: v for k, v in saved.items() if not k.startswith(f"{self.id}/")}
        if keep != saved:
            self.app.save_ui_state(pane_sizes=keep)  # type: ignore[attr-defined]
        self._apply([])

    def _apply(self, sizes: list[int]) -> None:
        if sizes == self._applied:
            return
        if sizes and len(sizes) != len(self.panes):
            return  # a panel disappeared while the mouse was down
        self._applied = sizes
        self.set_class(bool(sizes), "-sized")
        if sizes:
            for pane, size in zip(self.panes, sizes, strict=True):
                if self.horizontal:
                    pane.styles.width = size
                else:
                    pane.styles.height = size
        else:
            for pane in self.children:
                pane.styles.width = None
                pane.styles.height = self._auto_heights.get(pane)
        self.post_message(self.Changed(self))

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._drag is None:
            edge = self._edge(event.screen_x, event.screen_y)
            self._highlight(self.panes[edge + 1] if edge is not None else None)

    def on_leave(self) -> None:
        self._highlight(None)

    def _highlight(self, pane: Widget | None) -> None:
        if pane is self._highlighted:
            return
        if self._highlighted is not None:
            self._highlighted.remove_class("-resize-edge")
        if pane is not None:
            pane.add_class("-resize-edge")
        self._highlighted = pane

    def _edge(self, x: int, y: int) -> int | None:
        panes = self.panes
        for i, (a, b) in enumerate(zip(panes, panes[1:])):
            if self.horizontal:
                if y in range(b.region.y, b.region.bottom) and (
                    x == b.region.x or x == a.region.right - 1 and a.styles.border_right[0]
                ):
                    return i
            elif x in range(b.region.x, b.region.right) and (
                y == b.region.y and (b.styles.border_top[0] or b.has_class("pane-handle"))
                or y == a.region.bottom - 1 and (a.styles.border_bottom[0] or isinstance(a, Split))
            ):
                return i
        return None

    def _dimensions(self) -> tuple[list[int], list[int]]:
        sizes = [w.region.width if self.horizontal else w.region.height for w in self.panes]
        return sizes, self._limits()

    def _save(self, space: int) -> None:
        sizes = self._saved()
        sizes[self._key] = {"space": space, "sizes": self._applied}
        self.app.save_ui_state(pane_sizes=sizes)  # type: ignore[attr-defined]


def limit_wheel(widget: Widget, event: events.MouseEvent, rows: int) -> None:
    """A single wheel notch must not skip past unseen rows in a very short pane."""
    if event.ctrl or event.shift or not 0 < rows < widget.app.scroll_sensitivity_y:
        return
    step = rows if isinstance(event, events.MouseScrollDown) else -rows
    y = max(0, min(widget.max_scroll_y, widget.scroll_offset.y + step))
    if y != widget.scroll_offset.y:
        widget.scroll_to(y=y, animate=False, immediate=True)
        event.prevent_default()
        event.stop()


class PaneScroll(VerticalScroll):
    """Page by the number of visible data lines. Home and End jump directly to the edge."""

    @property
    def page_rows(self) -> int:
        return max(1, self.scrollable_content_region.height)

    @on(events.MouseScrollUp)
    @on(events.MouseScrollDown)
    def _wheel(self, event: events.MouseEvent) -> None:
        limit_wheel(self, event, self.page_rows)

    def action_scroll_home(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.scroll_home(animate=False)

    def action_scroll_end(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.scroll_end(animate=False)

    def action_page_up(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.scroll_relative(y=-self.page_rows, animate=False)

    def action_page_down(self) -> None:
        if not self.allow_vertical_scroll:
            raise SkipAction()
        self.scroll_relative(y=self.page_rows, animate=False)


class TextPane(PaneScroll):
    """Read-only content with its own viewport and an optional fixed heading."""

    FOCUS_ON_CLICK = False                 # border presses leave focus where it was before a resize

    @property
    def page_rows(self) -> int:
        return max(1, super().page_rows - int(self.heading.display))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if self.can_focus and event.button == 1 and self.content_region.contains(*event.screen_offset):
            self.focus(scroll_visible=False)

    def __init__(self, *, id: str, classes: str = "box") -> None:
        self.heading = Static("", classes="pane-heading")
        self.heading.display = False
        self.body = Static("", classes="pane-text")
        super().__init__(self.heading, self.body, id=id, classes=classes)

    def update(self, content: Any, *, heading: Any = None) -> None:
        self.heading.display = heading is not None
        if heading is not None:
            self.heading.update(heading)
        self.body.update(content)
