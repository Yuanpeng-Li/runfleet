"""[WP3] Textual screens.

``FleetScreen`` is the base of every full screen: it receives store changes from the app, answers the questions the
app's global actions ask ("which host / job / targets are current?", "which help contexts apply?") and reports
which hosts it shows so the app can publish visibility levels to the poller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.screen import Screen
from textual.widgets import OptionList

from runfleet.models import Job, JobKey, Visibility
from runfleet.ui.messages import ClockTick, FleetChanged

if TYPE_CHECKING:
    from runfleet.ui.app import RunFleetApp


def dialog_list_room(screen_height: int, cap: int, reserved: int = 0) -> int:
    """Rows a list in a dialog may take: at most ``cap``, and no more than the dialog has (``.dialog``: 90 % of the
    screen, less its border and ``reserved`` rows of other content). A fixed ``max-height`` alone lets a short terminal
    clip the list's bottom rows inside the box, so the highlighted row could sit there unseen (OptionList scrolls only
    within its own height)."""
    return max(3, min(cap, screen_height * 9 // 10 - 2 - reserved))


class DialogList(OptionList):
    """Keep an option in view after reflow and page through entries taller than the dialog."""

    select_on_scroll = True

    def _visible_options(self, top: int) -> list[int]:
        # Reuse OptionList's read-only line map so wrapped names, GPU indices
        # and disabled type headers take exactly the space Textual drew.
        lines = self._lines[top:top + self.scrollable_content_region.height]
        return [index for index, _ in lines if not self.options[index].disabled]

    def on_resize(self) -> None:
        # OptionList rebuilds its line map on resize but keeps the old scroll
        # offset. Narrowing a dialog can leave Enter targeting a hidden row.
        self.call_after_refresh(self._reveal_highlight)

    def _reveal_highlight(self) -> None:
        if (self.is_mounted and self.highlighted is not None
                and self.highlighted not in self._visible_options(self.scroll_offset.y)):
            self.scroll_to_highlight()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if not self.is_mounted or round(old_value) == round(new_value):
            return
        visible = self._visible_options(round(new_value))
        if self.highlighted not in visible:
            # Don't let highlighting a tall option realign the viewport.
            index = None
            if visible and self.select_on_scroll:
                index = visible[0] if new_value > old_value else visible[-1]
            self.set_reactive(OptionList.highlighted, index)

    def action_cursor_down(self) -> None:
        if self.highlighted is None and (visible := self._visible_options(self.scroll_offset.y)):
            self.highlighted = visible[0]
        else:
            super().action_cursor_down()

    def action_cursor_up(self) -> None:
        if self.highlighted is None and (visible := self._visible_options(self.scroll_offset.y)):
            self.highlighted = visible[-1]
        else:
            super().action_cursor_up()

    def _page(self, direction: int) -> None:
        # A single partition can contain hundreds of wrapped node names.
        # Page from the viewport, not the first line of the selected option.
        height = max(1, self.scrollable_content_region.height - 1)
        top = max(0, min(self.max_scroll_y, self.scroll_offset.y + direction * height))
        visible = self._visible_options(top)
        if not visible:
            self.highlighted = None  # a page of disabled actions alone
        elif direction > 0 and top == self.max_scroll_y:
            self.highlighted = visible[-1]
        else:
            self.highlighted = visible[0]
        self.scroll_to(y=top, animate=False, immediate=True)

    def action_page_down(self) -> None:
        self._page(1)

    def action_page_up(self) -> None:
        self._page(-1)


class ActionList(DialogList):
    """A wheel scroll alone must never select a new command, watch or port to stop."""

    select_on_scroll = False


class FleetScreen(Screen[Any]):
    """Base class for RunFleet's full screens (not modals)."""

    HELP_CONTEXTS: tuple[str, ...] = ("global",)
    HELP_TITLE = "RunFleet"

    @property
    def rf(self) -> RunFleetApp:
        return self.app  # type: ignore[return-value]

    # ---- questions the app asks
    def help_contexts(self) -> list[str]:
        return list(self.HELP_CONTEXTS)

    def legend_contexts(self) -> list[str]:
        """Contexts of the help overlay's glyph legend (the key contexts, unless a screen shows more glyphs)."""
        return self.help_contexts()

    def help_title(self) -> str:
        return self.HELP_TITLE

    def current_host(self) -> str | None:
        return None

    def current_job(self) -> Job | None:
        return None

    def action_targets(self) -> list[JobKey]:
        job = self.current_job()
        return [job.key] if job is not None else []

    def visibility(self) -> dict[str, Visibility]:
        """Hosts this screen shows (others are HIDDEN)."""
        return {}

    def escape(self) -> bool:
        """Handle ``esc`` locally (close overlay, clear filter, clear marks); True if consumed."""
        return False

    # ---- data flow
    def refresh_data(self, changes: FleetChanged | None) -> None:
        """Re-read the store; ``None`` = full refresh (mount, resume, scope change)."""

    def on_fleet_changed(self, message: FleetChanged) -> None:
        self.refresh_data(message)

    def on_clock_tick(self, message: ClockTick) -> None:
        self.refresh_time()

    def refresh_time(self) -> None:
        """1 Hz: time-derived text only."""

    def on_resize(self) -> None:
        self.rf.check_size()

    def on_screen_resume(self) -> None:
        if self.rf._host_gone(self):         # its host left the fleet (Settings): close instead of refreshing
            self.app.call_later(self.rf._forget_removed_hosts)
            return
        self.rf.update_visibility()
        self.refresh_data(None)
