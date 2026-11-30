"""Roomy Fleet view in the app (DESIGN.md §7.4): the wrap fix, the ui.json ``fleet_layout`` switch, the fleet panel,
and heights that stay put while the demo world runs for an hour."""

from __future__ import annotations

import re
from typing import Any

import pytest

from runfleet.core.clock import ManualClock
from runfleet.models import JobKey
from runfleet.ui import fleet_layout
from runfleet.ui.app import RunFleetApp
from runfleet.ui.widgets.fleet_panel import FleetPanel
from runfleet.ui.widgets.fleet_view import FleetTable, FleetView
from runfleet.ui.widgets.host_card import HostCard
from tests.ui.fakes import T0, FakeService


def _app(**kwargs: Any) -> RunFleetApp:
    svc = FakeService(ManualClock(T0))
    return RunFleetApp(svc, clock=svc.clock, animations=False, **kwargs)  # type: ignore[arg-type]


def _rows(app: RunFleetApp) -> list[list[HostCard]]:
    cards = list(app.screen.query(HostCard))
    cols = fleet_layout.columns_for(app.screen.query_one(FleetView).size.width)
    return [cards[i:i + cols] for i in range(0, len(cards), cols)]


async def test_cards_never_wrap_at_100x30() -> None:
    """The scrollbar gutter is reserved: lines are fitted to the real card width, rows keep one height."""
    app = _app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        assert view.plan is not None and view.plan.tier == 0
        for row in _rows(app):
            tallest = max(len(c.lines) for c in row)
            for card in row:                          # a wrapped line would make one card taller than its lines
                assert card.size.height == tallest, card.host
                assert all(line.cell_len <= card.size.width for line in card.lines), card.host


async def test_fleet_layout_switch_is_live_and_saved() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        panel = app.screen.query_one(FleetPanel)
        assert view.plan is not None and view.plan.tier == 1 and panel.display
        app.set_fleet_layout("compact")
        await pilot.pause(0.3)
        assert app.ui_state["fleet_layout"] == "compact"
        assert view.plan.tier == 0 and not panel.display
        app.set_fleet_layout("auto")
        await pilot.pause(0.3)
        assert app.ui_state["fleet_layout"] == "auto" and view.plan.tier == 1 and panel.display


async def test_palette_has_the_fleet_layout_commands() -> None:
    from runfleet.ui.commands import RunFleetCommands

    app = _app()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.pause(0.1)
        provider = RunFleetCommands(app.screen)
        names = [name for name, _cb, _help in provider._commands()]
        assert "Fleet: roomy cards" in names and "Fleet: compact cards" in names


async def test_panel_is_not_a_card() -> None:
    """Deep review X: a click on the panel moved the focus off the selected card (to the scroll container), and the
    old check here (arrow right from the last card) could not fail."""
    app = _app()
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        panel = app.screen.query_one(FleetPanel)
        view = app.screen.query_one(FleetView)
        assert panel.display and not panel.can_focus
        names = app.host_names()
        view.selected = names[1]
        view.focus_selection()
        await pilot.pause(0.1)
        blank = next(i for i, k in enumerate(panel.row_keys) if k is None)     # a line that opens nothing
        await pilot.click(FleetPanel, offset=(10, blank + 1))
        await pilot.pause(0.2)
        focused = app.screen.focused
        assert isinstance(focused, HostCard) and focused.host == names[1] and view.selected == names[1]


async def test_empty_fleet_message_follows_the_theme() -> None:
    """Deep review N: the empty-fleet message was built once and kept the old palette after a theme switch."""
    import dataclasses

    from textual.widgets import Static

    from runfleet.ui import theme
    from tests.ui.fakes import build_world

    cfg, _states = build_world()
    svc = FakeService(ManualClock(T0), world=(dataclasses.replace(cfg, hosts=()), []))
    app = RunFleetApp(svc, clock=svc.clock, animations=False, persist_state=False)  # type: ignore[arg-type]
    try:
        async with app.run_test(size=(120, 35)) as pilot:
            await pilot.pause(0.3)
            empty = app.screen.query_one("#fleet-empty", Static)
            dark = theme.muted()
            app.set_theme_choice("light")
            await pilot.pause(0.3)
            assert theme.muted() != dark
            styles = {str(span.style) for span in empty.content.spans}    # type: ignore[union-attr]
            assert theme.muted() in styles and dark not in styles
    finally:
        theme.configure("dark")


@pytest.mark.parametrize(("size", "panel"), [((80, 24), False), ((172, 62), True)])
async def test_help_legend_has_panel_glyphs_only_with_the_panel(size: tuple[int, int], panel: bool) -> None:
    """Review: `?` at 80×24 listed the fleet panel's glyphs although there is no panel in table mode."""
    from runfleet.ui.screens.help import HelpScreen

    app = _app()
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.3)
        await pilot.press("question_mark")
        await pilot.pause(0.3)
        assert isinstance(app.screen, HelpScreen)
        assert ("fleet_panel" in app.screen.legend_contexts) is panel
        body = str(app.screen.query_one("#help-body").render())
        assert ("what changed" in body) is panel


def _demo() -> tuple[RunFleetApp, Any, ManualClock]:
    try:
        from runfleet.core.service import FleetService
        from runfleet.demo.transport import DemoTransport
        from runfleet.demo.world import DemoWorld, demo_ui_state
    except ImportError as exc:      # pragma: no cover
        pytest.skip(f"demo stack not available: {exc!r}")
    clock = ManualClock(T0)
    world = DemoWorld(seed=7, now=clock.now, latency_scale=0.0, stream_poll_s=0.05)
    service = FleetService(world.fleet_config(), lambda h: DemoTransport(h, world), clock, None)
    service.lock_path = False
    app = RunFleetApp(service, clock=clock, animations=False, persist_state=False,
                      initial_state=demo_ui_state(clock.now()))
    return app, service, clock


@pytest.mark.parametrize("size", [(172, 62), (120, 40)])
async def test_heights_stay_put_for_an_hour(size: tuple[int, int]) -> None:
    """60 simulated minutes in 5 s steps on the demo stack: jobs start, end and fail, the heights never move and no
    line is wider than its card."""
    app, service, clock = _demo()
    async with app.run_test(size=size) as pilot:
        for _ in range(60):
            await pilot.pause(0.05)
            if any(True for _ in service.store.jobs()):
                break
        clock.advance(5)
        await pilot.pause(0.5)
        view = app.screen.query_one(FleetView)
        panel = app.screen.query_one(FleetPanel)
        first = view.plan
        assert first is not None and first.tier == 1 and first.panel is not None
        heights = [c.size.height for c in app.screen.query(HostCard)]
        panel_h = panel.size.height
        for step in range(720):
            clock.advance(5)
            await pilot.pause(0.01 if step % 12 else 0.05)
            if step % 12 == 11:                       # once a simulated minute: everything settled
                await pilot.pause(0.05)
                assert view.plan == first
                assert [c.size.height for c in app.screen.query(HostCard)] == heights
                assert panel.size.height == panel_h
                for card in app.screen.query(HostCard):
                    assert all(line.cell_len <= first.inner for line in card.lines), card.host
                assert all(line.cell_len <= panel.content_region.width + 1 for line in panel.lines)


# ---------------------------------------------------------------- opening entries from the Fleet view
def _card(app: RunFleetApp, host: str) -> HostCard:
    return next(c for c in app.screen.query(HostCard) if c.host == host)


async def test_click_on_a_card_job_row_opens_that_job() -> None:
    """A click on a list row opens the job it shows; a click on the summary still only selects the card."""
    from runfleet.ui.screens.job_detail import JobDetailScreen
    from runfleet.ui.screens.main import MainScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        card = _card(app, "vega")
        row = next(i for i, k in enumerate(card.row_keys) if k is not None)
        key = card.row_keys[row]
        assert key is not None and app.store.job(key) is not None
        await pilot.click(card, offset=(20, 1))                   # the first summary line: select only
        await pilot.pause(0.2)
        assert isinstance(app.screen, MainScreen) and app.screen.focused is card
        await pilot.click(card, offset=(20, row + 1))             # + 1: the top border
        await pilot.pause(0.3)
        assert isinstance(app.screen, JobDetailScreen) and app.screen.key == key


async def test_click_on_a_panel_activity_row_opens_that_job() -> None:
    from runfleet.ui.screens.job_detail import JobDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        panel = app.screen.query_one(FleetPanel)
        row = next(i for i, k in enumerate(panel.row_keys) if isinstance(k, JobKey))
        key = panel.row_keys[row]
        assert isinstance(key, JobKey)
        job = app.store.job(key)
        assert job is not None and job.name[:12] in panel.lines[row].plain
        await pilot.click(FleetPanel, offset=(10, row + 1))
        await pilot.pause(0.3)
        assert isinstance(app.screen, JobDetailScreen) and app.screen.key == key


async def test_click_on_a_panel_free_row_says_where_and_opens_the_host() -> None:
    """A free-GPU row opens the dialog for that type (its spots add up to the row); enter opens the host there; the
    header opens every type; `g` does too, and a clickable row is underlined under the mouse."""
    from textual.widgets import OptionList

    from runfleet.ui import fleet_layout
    from runfleet.ui.screens.free_gpus import FreeGpusScreen
    from runfleet.ui.screens.host_detail import HostDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        panel = app.screen.query_one(FleetPanel)
        assert panel.row_keys[0] == fleet_layout.ALL_FREE
        counts = {i: int(m.group(1)) for i, k in enumerate(panel.row_keys)
                  if isinstance(k, str) and k != fleet_layout.ALL_FREE
                  and (m := re.match(r"\s*\D.*?\s(\d+)(\s|$)", panel.lines[i].plain))}
        row = next(i for i, n in counts.items() if n)
        key = panel.row_keys[row]
        await pilot.hover(FleetPanel, offset=(10, row + 1))
        await pilot.pause(0.1)
        assert panel._hover == row
        await pilot.click(FleetPanel, offset=(10, row + 1))
        await pilot.pause(0.3)
        screen = app.screen
        assert isinstance(screen, FreeGpusScreen) and screen.only == key
        assert sum(s.free for _k, spots in screen.groups for s in spots) == counts[row]
        target = screen.targets[0]
        screen.query_one(OptionList).action_select()
        await pilot.pause(0.3)
        detail = app.screen
        assert isinstance(detail, HostDetailScreen) and detail.host == target.host
        if target.partition is not None:
            assert detail.partition == target.partition and detail.free_only
        await pilot.press("escape")
        await pilot.pause(0.2)
        await pilot.click(FleetPanel, offset=(10, 1))
        await pilot.pause(0.3)
        assert isinstance(app.screen, FreeGpusScreen) and app.screen.only is None
        await pilot.press("escape")
        await pilot.pause(0.2)
        await pilot.press("g")
        await pilot.pause(0.3)
        assert isinstance(app.screen, FreeGpusScreen) and app.screen.only is None


def _with_needs(app: RunFleetApp) -> None:
    """A fresh failure on vega and a k2 job low on time, on top of lyra's two older failures."""
    from datetime import timedelta

    from runfleet.models import JobState
    from tests.ui.fakes import slurm_job

    svc: Any = app.service
    svc.put_job(slurm_job("vega", "724999", "orb-eval--voc--s47--a01", JobState.FAILED,
                          elapsed=timedelta(hours=1), ended_ago=120, exit_code=1))
    svc.put_job(slurm_job("k2", "2334999", "orb-swp--train--cifar-short--s43--a02", JobState.RUNNING,
                          elapsed=timedelta(minutes=55), limit=timedelta(hours=1), node="n-40-01"))


@pytest.mark.parametrize("size", [(172, 62), (100, 30), (80, 24)])
async def test_needs_you_picker_in_every_layout(size: tuple[int, int]) -> None:
    """`a` lists what needs the user fleet-wide in rank order (roomy, compact cards and the narrow table alike);
    enter opens the highlighted job."""
    from textual.widgets import OptionList

    from runfleet.ui.screens.attention import AttentionScreen
    from runfleet.ui.screens.job_detail import JobDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.3)
        _with_needs(app)
        await pilot.pause(0.3)
        await pilot.press("a")
        await pilot.pause(0.3)
        assert isinstance(app.screen, AttentionScreen)
        assert [str(e.key) for e in app.screen.entries] == [
            "vega:724999", "k2:2334999", "lyra:31354789", "lyra:31327454"]
        menu = app.screen.query_one(OptionList)
        first = str(menu.get_option_at_index(0).prompt)
        assert "vega" in first and "724999" in first and "orb-eval--voc--s47--a01" in first and "exit 1" in first
        second = str(menu.get_option_at_index(1).prompt)
        assert "orb-swp--train--cifar-short--s43--a02" in second and "low on time" in second
        await pilot.press("j")
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert isinstance(app.screen, JobDetailScreen) and app.screen.key == JobKey("k2", "2334999")


async def test_needs_you_picker_closes_and_warns_about_a_gone_job() -> None:
    from runfleet.models import JobKey
    from runfleet.ui.screens.attention import AttentionScreen
    from runfleet.ui.screens.main import MainScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.3)
        await pilot.press("a")
        await pilot.pause(0.3)
        assert isinstance(app.screen, AttentionScreen)
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert isinstance(app.screen, MainScreen)
        await pilot.press("a")
        await pilot.pause(0.3)
        svc: Any = app.service
        svc.store.remove_job(JobKey("lyra", "31354789"))            # gone while the picker is open
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert isinstance(app.screen, MainScreen)
        assert any("no longer listed" in str(n.message) for n in app._notifications)


async def test_needs_you_list_fits_a_short_terminal() -> None:
    """Review fix: with many two-line entries at 80×24 the list stays inside the dialog (a list taller than the box was
    clipped, and the highlighted entry could sit unseen below it)."""
    from datetime import timedelta

    from textual.widgets import OptionList

    from runfleet.models import JobState
    from runfleet.ui.screens.attention import AttentionScreen
    from tests.ui.fakes import slurm_job

    app = _app(persist_state=False)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.3)
        svc: Any = app.service
        for i in range(20):
            svc.put_job(slurm_job("vega", f"7250{i:02d}", f"orb-eval--voc--s47--a{i:02d}--a-long-name-that-wraps",
                                  JobState.FAILED, elapsed=timedelta(hours=1), ended_ago=120 + i, exit_code=1))
        await pilot.pause(0.3)
        await pilot.press("a")
        await pilot.pause(0.3)
        assert isinstance(app.screen, AttentionScreen)
        menu = app.screen.query_one(OptionList)
        box = app.screen.query_one("#attention-box")
        assert menu.option_count >= 20
        for _ in range(11):
            await pilot.press("j")
        await pilot.pause(0.2)
        assert menu.region.bottom <= box.region.bottom - 1             # inside the bottom border
        assert menu.max_scroll_y > 0 and menu.scroll_y > 0                # it scrolls to the highlighted entry
        await pilot.resize_terminal(80, 40)
        await pilot.pause(0.3)
        assert menu.region.height == 24                                  # a tall terminal: the usual 24 rows


async def test_a_resubmitted_failure_leaves_the_needs_you_picker_but_stays_on_its_card() -> None:
    """lyra's PREEMPTED 31354789 resubmitted as 31358335 (completed): `a` no longer lists it, its card row says what
    carries it on, and the counts (history) do not change."""
    import dataclasses
    from datetime import timedelta

    from runfleet.models import JobState
    from runfleet.ui.screens.attention import AttentionScreen
    from tests.ui.fakes import slurm_job

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        _with_needs(app)
        svc: Any = app.service
        new = slurm_job("lyra", "31358335", "orb-swp--train--places-cosinewarm--s47--a01", JobState.COMPLETED,
                        elapsed=timedelta(hours=2), ended_ago=15 * 3600, submit_ago=17.5 * 3600, exit_code=0,
                        gpu_type="rtx6000", node="r71-00", partition="flex-gpu", user="alice07")
        svc.put_job(dataclasses.replace(new, is_mine=True))
        await pilot.pause(0.3)
        lyra = next(c for c in app.screen.query(HostCard) if c.host == "lyra")
        text = "\n".join(x.plain for x in lyra.lines)
        assert "→ 31358335 CD" in text and "F 2" in text
        await pilot.press("a")
        await pilot.pause(0.3)
        assert isinstance(app.screen, AttentionScreen)
        assert [str(e.key) for e in app.screen.entries] == ["vega:724999", "k2:2334999", "lyra:31327454"]


# ---------------------------------------------------------------- scrolling lists, dragged sizes, Auto
async def test_wheel_scrolls_a_list_that_does_not_fit_and_clicks_follow() -> None:
    from textual import events

    from runfleet.ui.screens.job_detail import JobDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(200, 40)) as pilot:
        await pilot.pause(0.3)
        panel = app.screen.query_one(FleetPanel)
        assert panel.scrollable and panel.border_subtitle is not None and "↓" in str(panel.border_subtitle)
        pinned = panel.shown_lines()[:3]
        await pilot._post_mouse_events([events.MouseScrollDown], panel, offset=(10, 5))
        await pilot._post_mouse_events([events.MouseScrollDown], panel, offset=(10, 5))
        await pilot.pause()
        assert panel.shown_lines()[:3] == pinned                      # the free part stays put …
        assert panel._offset == 2 and "↑2" in str(panel.border_subtitle)   # … the activity rows move
        assert app.screen.query_one("#fleet-cards").scroll_y == 0     # the page did not move
        rows = panel.shown_lines()
        row = next(r for r, i in enumerate(rows) if isinstance(panel.row_keys[i], JobKey))
        key = panel.row_keys[rows[row]]
        await pilot.click(panel, offset=(30, row + 1))
        await pilot.pause(0.3)
        assert isinstance(app.screen, JobDetailScreen) and app.screen.key == key


async def test_a_card_list_scrolls_under_its_summary() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        card = _card(app, "k2")
        lines = [x.plain for x in card.lines]
        card.show_lines(card.lines * 3, card.row_keys * 3, 10, pinned=5)    # three times the jobs, 10 rows
        assert card.scrollable and card.shown_lines() == list(range(10))
        card.focus()
        await pilot.press("pagedown")
        shown = card.shown_lines()
        assert shown[:5] == [0, 1, 2, 3, 4] and shown[5] == 9 and card.lines[0].plain == lines[0]
        assert card.scroll_lines(-99) and card.shown_lines() == list(range(10))
        assert not card.scroll_lines(-1)                                  # at the top: the wheel goes to the page


async def _drag(pilot: Any, widget: Any, start: tuple[int, int], end: tuple[int, int]) -> None:
    from textual import events

    await pilot.mouse_down(widget, offset=start)
    await pilot._post_mouse_events([events.MouseMove], widget, offset=end, button=1)    # the button held
    await pilot.mouse_up(widget, offset=end)
    await pilot.pause(0.2)


async def test_swap_panel_and_host_by_title_then_restore_saved_order(monkeypatch: Any, tmp_path: Any) -> None:
    from textual import events

    monkeypatch.setattr("runfleet.ui.app.ui_state_path", lambda: tmp_path / "ui.json")
    app = _app()
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause()
        view = app.screen.query_one(FleetView)
        names = app.host_names()
        panel = view.query_one(FleetPanel)
        first = _card(app, names[0])
        await pilot.mouse_down(panel, offset=(5, 0))
        await pilot._post_mouse_events([events.MouseMove], first, offset=(5, 4), button=1)
        assert first.has_class("-drop-target")
        await pilot.mouse_up(first, offset=(5, 4))
        await pilot.pause()
        assert app.ui_state["fleet_order"] == ["*", *names[1:], names[0]]
        assert view.plan is not None and view.plan.panel_cell() == (0, 0)
        assert panel.region.y == _card(app, names[1]).region.y and panel.region.x < first.region.x
        assert app.host_names() == names and _card(app, names[0]) is first and first.index == 1

    reopened = _app()
    async with reopened.run_test(size=(172, 62)) as pilot:
        await pilot.pause()
        view = reopened.screen.query_one(FleetView)
        assert view.query_one("#fleet-grid").children[0] is view.query_one(FleetPanel)
        await pilot.press("equals_sign")
        await pilot.pause()
        assert reopened.ui_state["fleet_order"] == []
        assert view.query_one("#fleet-grid").children[-1] is view.query_one(FleetPanel)


async def test_keyboard_swaps_hosts_in_cards_and_table() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        view = app.screen.query_one(FleetView)
        first, second, *_ = app.host_names()
        await pilot.press("shift+right")
        await pilot.pause()
        assert [c.host for c in view.query(HostCard)][:2] == [second, first]
        assert view.selected == first and app.screen.focused is _card(app, first)
        await pilot.press("left")
        assert view.selected == second
        await pilot.resize_terminal(80, 40)
        await pilot.pause()
        table = view.query_one(FleetTable)
        assert table.cursor_key == second and table.get_row_index(first) == 1
        await pilot.press("shift+right")
        await pilot.pause()
        assert table.cursor_key == view.selected == second and table.get_row_index(second) == 1
        assert str(table.get_cell(second, "num")) == "2"


async def test_first_swap_in_cli_subset_preserves_hidden_host_positions() -> None:
    app = _app(persist_state=False)
    # Simulate CLI arguments in a different order from the five hosts on disk.
    hosts = app.store.hosts
    subset = {name: hosts[name] for name in ("lynx", "vega", "lyra")}
    hosts.clear()
    hosts.update(subset)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.press("shift+right")
        await pilot.pause()
        assert [card.host for card in app.screen.query(HostCard)] == ["vega", "lynx", "lyra"]
        assert app.ui_state["fleet_order"] == ["k2", "vega", "lynx", "labstation", "lyra", "*"]


async def test_drag_a_border_resizes_rows_and_columns_and_is_kept(tmp_path: Any) -> None:
    app = _app()
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        before = view.plan
        assert before is not None and before.tier == 1
        k2 = _card(app, "k2")
        h = k2.region.height
        await _drag(pilot, k2, (5, h - 1), (5, h + 3))                 # the bottom border, 4 lines down
        after = view.plan
        assert after is not None and after.sizing == "custom"
        assert after.heights[0] == before.heights[0] + 4 and after.heights[1] == before.heights[1] - 4
        w = k2.region.width
        await _drag(pilot, k2, (w - 1, 5), (w + 9, 5))                 # the right border, 10 cells right
        assert view.plan is not None and view.plan.widths[0] == w + 10
        assert _card(app, "k2").region.width == w + 10 and _card(app, "lyra").region.width == w + 10
        assert view.plan.heights[0] == after.heights[0]                # the rows stay as dragged
        saved = app.ui_state["fleet_sizes"]
        assert "ncols" not in saved and "2" in saved["cols"] and "2x5" in saved["rows"]
        assert fleet_layout.sizing_from(app.ui_state) == view.sizing
        await pilot.press("equals_sign")
        await pilot.pause(0.2)
        assert view.plan == before and app.ui_state["fleet_sizes"] == {}


async def test_a_press_on_a_border_that_does_not_move_selects_the_card() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        vega = _card(app, "vega")
        await pilot.click(vega, offset=(10, vega.region.height - 1))
        await pilot.pause(0.2)
        assert app.screen.focused is vega and view.plan is not None and view.plan.sizing == "default"


async def test_auto_layout_toggles_and_a_drag_leaves_it() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(200, 40)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        assert view.plan is not None and view.plan.cols == 3
        await pilot.press("L")
        await pilot.pause(0.3)
        auto = view.plan
        assert auto is not None and auto.sizing == "auto" and app.ui_state["fleet_sizing"] == "auto"
        for card in app.screen.query(HostCard):                       # every card shows all it lists
            assert not card.scrollable, card.host
        assert len(list(app.screen.query(HostCard))) and auto.cols == 2 and auto.wide
        k2 = _card(app, "k2")
        h = k2.region.height
        await _drag(pilot, k2, (5, h - 1), (5, h + 1))
        assert view.sizing.mode == "default" and view.plan is not None and view.plan.sizing == "custom"
        assert view.plan.cols == 2 and view.plan.heights[0] == auto.heights[0] + 2   # from Auto's sizes
        await pilot.press("L")
        await pilot.pause(0.2)
        assert view.plan.sizing == "auto"
        await pilot.press("L")
        await pilot.pause(0.2)
        assert view.plan.sizing == "custom"                           # Auto off: the dragged sizes again


async def test_a_scrolled_list_keeps_its_place_when_rows_arrive() -> None:
    from rich.text import Text

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        card = _card(app, "k2")
        lines = [Text(f"row {i}") for i in range(30)]
        keys: list[Any] = [None] * 5 + [JobKey("k2", str(i)) for i in range(5, 30)]
        card.show_lines(lines, keys, 10, pinned=5)
        card.scroll_lines(4)
        before = [card.lines[i].plain for i in card.shown_lines()]
        card.show_lines(lines[:5] + [Text("new")] + lines[5:], keys[:5] + [JobKey("k2", "new")] + keys[5:], 10, 5)
        assert [card.lines[i].plain for i in card.shown_lines()] == before


async def test_a_lost_release_ends_the_drag() -> None:
    from textual import events

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        k2 = _card(app, "k2")
        h = k2.region.height
        await pilot.mouse_down(k2, offset=(5, h - 1))
        await pilot._post_mouse_events([events.MouseMove], k2, offset=(5, h + 2), button=1)
        await pilot.pause(0.1)
        dragged = view.plan
        assert dragged is not None and dragged.sizing == "custom" and not app.screen.selections
        await pilot._post_mouse_events([events.MouseMove], k2, offset=(5, h - 6))   # no button: released elsewhere
        await pilot._post_mouse_events([events.MouseMove], k2, offset=(5, h - 8))
        await pilot.pause(0.1)
        assert view.plan == dragged and app.mouse_captured is None


async def test_a_row_drag_does_not_pin_the_column_count() -> None:
    app = _app(persist_state=False)
    async with app.run_test(size=(200, 62)) as pilot:
        await pilot.pause(0.3)
        view = app.screen.query_one(FleetView)
        k2 = _card(app, "k2")
        h = k2.region.height
        await _drag(pilot, k2, (5, h - 1), (5, h + 2))
        assert view.sizing.ncols is None
        await pilot.resize_terminal(172, 62)
        await pilot.pause(0.3)
        assert view.plan is not None and view.plan.cols == 2 and view.plan.wide


async def test_the_anchor_tells_rows_of_one_job_apart() -> None:
    from rich.text import Text

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        card = _card(app, "k2")
        job = JobKey("k2", "1")
        lines = [Text(f"row {i}") for i in range(30)]
        keys: list[Any] = [None] * 5 + [job if i in (6, 12) else JobKey("k2", f"x{i}") for i in range(5, 30)]
        card.show_lines(lines, keys, 10, pinned=5)
        card.scroll_lines(7)                                         # row 12 (the job's older row) on top
        before = card.shown_lines()
        card.show_lines(lines, keys, 10, pinned=5)                   # the same lines again: nothing moves
        assert card.shown_lines() == before


async def test_double_click_on_a_border_opens_the_host() -> None:
    from runfleet.ui.screens.host_detail import HostDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        vega = _card(app, "vega")
        await pilot.double_click(vega, offset=(10, vega.region.height - 1))
        await pilot.pause(0.3)
        assert isinstance(app.screen, HostDetailScreen)
        assert sum(isinstance(s, HostDetailScreen) for s in app.screen_stack) == 1      # opened once


async def test_double_click_on_a_border_through_the_app_opens_the_host() -> None:
    """Through App.on_event (where Textual makes the Click and counts the chain), not pilot.double_click."""
    from textual import events

    from runfleet.ui.screens.host_detail import HostDetailScreen

    app = _app(persist_state=False)
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause(0.3)
        vega = _card(app, "vega")
        x, y = vega.region.x + 10, vega.region.bottom - 1
        for _ in range(2):
            for kind in (events.MouseDown, events.MouseUp):
                app.post_message(kind(None, x, y, 0, 0, 1, False, False, False, screen_x=x, screen_y=y))
                await pilot.pause(0.05)
        await pilot.pause(0.3)
        assert isinstance(app.screen, HostDetailScreen)
