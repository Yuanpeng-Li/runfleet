"""End-to-end pointer and keyboard checks on overflowing panels, using only FakeService."""

from __future__ import annotations

import dataclasses
from typing import Any

from textual import events
from textual.widgets import DataTable, OptionList, TabbedContent

from runfleet.backends.base import ActionSpec
from runfleet.models import JobKey
from runfleet.ui.screens.account import AccountScreen
from runfleet.ui.screens.action_menu import ActionMenuScreen
from runfleet.ui.screens.host_detail import HostDetailScreen
from runfleet.ui.widgets.job_table import JobTable
from runfleet.ui.widgets.node_table import NodeTable
from runfleet.ui.widgets.panes import Split, TextPane, fit_sizes
from tests.ui.test_node_occupants import _job
from tests.ui.fakes import T0


def _visible(app: Any) -> list[str]:
    """The composited cells, including the parent viewport and docked header/footer."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


async def _drag(pilot: Any, x: int, y: int, dx: int = 0, dy: int = 0) -> None:
    await pilot.mouse_down(offset=(x, y))
    await pilot._post_mouse_events([events.MouseMove], None, offset=(x + dx, y + dy), button=1)
    await pilot.mouse_up(offset=(x + dx, y + dy))
    await pilot.pause()
    assert pilot.app.mouse_captured is None


async def _wheel(pilot: Any, widget: Any, row: int = 2, *, up: bool = False) -> None:
    event = events.MouseScrollUp if up else events.MouseScrollDown
    await pilot._post_mouse_events([event], widget, offset=(6, row))
    await pilot.pause()


def _busy_node(svc: Any, jobs: int = 28) -> None:
    state = svc.store.hosts["k2"]
    snap = state.snapshot
    many = tuple(_job(f"9000{i:02}", f"user{i}", 1, i) for i in range(1, jobs + 1))
    nodes = tuple(dataclasses.replace(n, jobs=many, jobs_at=T0) if n.name == "n-31-01" else n for n in snap.nodes)
    state.snapshot = dataclasses.replace(snap, nodes=nodes)


def test_split_minimums_and_rounding() -> None:
    assert fit_sizes([10, 10, 10], [4, 4, 4], 31) == [10, 11, 10]
    assert fit_sizes([20, 5, 5], [4, 4, 4], 16) == [8, 4, 4]
    assert fit_sizes([20, 5, 5], [4, 4, 4], 10) == [4, 4, 4]


async def test_occupants_wheel_keyboard_refresh_and_node_change(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, HostDetailScreen)
        nodes = screen.query_one(NodeTable)
        box = screen.query_one("#onnode-box", TextPane)
        outer = screen.query_one("#cluster-layout")
        assert app.focused is nodes and nodes.cursor_key == "n-31-01"
        assert box.max_scroll_y > 0 and "900001" in _visible(app)[box.body.region.y]
        assert f"1–{box.size.height - 1}/28" in str(box.border_title)
        await _wheel(pilot, box)
        assert box.scroll_y > 0 and outer.scroll_y == 0
        assert app.focused is nodes
        await pilot.press("tab", "pagedown")
        assert app.focused is box and box.scroll_y > 2
        await pilot.press("end")
        await pilot.pause()
        assert "JOB " in _visible(app)[box.region.y + 1]
        assert "900028" in _visible(app)[box.region.bottom - 2]
        assert "–28/28" in str(box.border_title) and "time limit" in str(box.border_subtitle)
        assert screen.action_targets() == []   # never act on the node cursor while reading someone else's jobs
        screen.refresh_data(None)
        await pilot.pause()
        assert "900028" in _visible(app)[box.region.bottom - 2]
        await pilot.press("pageup", "up")
        assert 0 < box.scroll_y < box.max_scroll_y
        await pilot.press("home")
        assert box.scroll_y == 0
        await pilot.press("end", "shift+tab", "down")
        await pilot.pause()
        assert app.focused is nodes and nodes.cursor_key != "n-31-01"
        assert box.scroll_y == 0 and box.max_scroll_y == 0
        assert "900028" not in str(box.body.render())


async def test_host_borders_give_space_to_neighbour_and_reset(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(160, 52)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        screen = app.screen
        group = screen.query_one("#cluster-layout", Split)
        nodes, box = screen.query_one("#nodes-box"), screen.query_one("#onnode-box")
        before = [w.region.height for w in group.panes]
        await _drag(pilot, 16, nodes.region.bottom - 1, dy=-5)
        after = [before[0], before[1] - 5, before[2] + 5, *before[3:]]
        assert [w.region.height for w in group.panes] == after
        assert box.region.y == nodes.region.bottom
        screen.refresh_data(None)
        await pilot.pause()
        assert [w.region.height for w in group.panes] == after
        await _drag(pilot, 11, box.region.y, dy=3)    # the other side of the same divider
        assert nodes.region.height == before[1] - 2 and box.region.height == before[2] + 2
        await pilot.press("escape")
        app.action_open_host("k2")
        await pilot.pause()
        group = app.screen.query_one("#cluster-layout", Split)
        assert [w.region.height for w in group.panes] == [before[0], before[1] - 2, before[2] + 2, *before[3:]]
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert all(w.region.height >= group.minimum[w.id] for w in group.panes)
        await pilot.resize_terminal(160, 52)
        await pilot.press("equals_sign")
        await pilot.pause()
        assert [w.region.height for w in group.panes] == before
        assert not app.ui_state["pane_sizes"]


async def test_minimum_terminal_inner_edge_passes_wheel_to_page(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(60, 16)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        group = app.screen.query_one("#cluster-layout", Split)
        box = app.screen.query_one("#onnode-box", TextPane)
        # Only one data row fits below the pinned header. A wheel notch or a
        # page key must not jump straight from the first job to the third.
        assert box.page_rows == 1
        await _wheel(pilot, box)
        assert box.scroll_y == 1 and any("900002" in line for line in _visible(app))
        await pilot.press("tab", "pagedown")
        assert box.scroll_y == 2 and any("900003" in line for line in _visible(app))
        await pilot.press("pageup")
        assert box.scroll_y == 1
        await _wheel(pilot, box, up=True)
        assert box.scroll_y == 0
        await pilot.press("end")
        await pilot.pause()
        assert app.focused is box and any("900028" in line for line in _visible(app))
        prev = group.scroll_y
        await _wheel(pilot, box)
        assert group.scroll_y > prev
        await pilot.press("tab", "tab", "end")
        await pilot.pause()
        assert app.focused.id == "caps-box"
        assert any("ssh k2" in line for line in _visible(app))


async def test_preview_both_axes_are_independent(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.press("tab")
        table = app.screen.query_one(JobTable)
        pane = app.screen.query_one("#preview")
        key = table.cursor_key
        await _drag(pilot, 5, pane.region.y, dy=-4)
        assert pane.region.height == 12 and table.cursor_key == key
        await pilot.resize_terminal(170, 35)
        await pilot.pause()
        width = table.region.width
        await _drag(pilot, pane.region.x, 8, dx=-10)
        assert table.region.width == width - 10 and sum(w for _, w in table.cols) == table.region.width - 2
        assert table.cursor_key == key and pane.region.right == 170
        await pilot.resize_terminal(120, 35)
        await pilot.pause()
        assert pane.region.height == 12
        await pilot.press("equals_sign")
        await pilot.pause()
        assert pane.region.height == 8
        await pilot.resize_terminal(170, 18)
        await pilot.pause()
        assert not pane.display and table.region.width == 170


async def test_terminal_resize_during_drag_keeps_preview_inside_window(make_app: Any) -> None:
    app, _svc = make_app()
    async with app.run_test(size=(210, 44)) as pilot:
        await pilot.press("tab")
        pane = app.screen.query_one("#preview")
        x = pane.region.x
        await pilot.mouse_down(offset=(x, 8))
        await pilot._post_mouse_events([events.MouseMove], None, offset=(x - 4, 8), button=1)
        await pilot.pause()
        assert pane.region.x == x - 4
        await pilot.resize_terminal(151, 36)
        await pilot.pause()
        assert app.mouse_captured is None
        await pilot.mouse_up(offset=(x - 6, 8))
        await pilot.pause()
        assert pane.region.right == 151
        await pilot.resize_terminal(210, 44)
        await pilot.pause()
        assert pane.region.x == x - 4 and pane.region.right == 210
        await pilot.resize_terminal(151, 36)
        await pilot.pause()
        assert pane.region.right == 151


async def test_summary_dividers_and_overflow_do_not_reopen_log(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(126, 40)) as pilot:
        app.open_job(JobKey("k2", "2332861"))
        await pilot.pause(0.2)
        screen = app.screen
        job, right = screen.query_one("#job-box"), screen.query_one("#right-col")
        resources, gpu = screen.query_one("#res-box"), screen.query_one("#gpu-box", TextPane)
        top, log = screen.query_one("#summary-top"), screen.query_one("#summary-log")
        widths = job.region.width, right.region.width
        heights = top.region.height, log.region.height
        await _drag(pilot, job.region.right - 1, job.region.y + 2, dx=7)
        assert job.region.width == widths[0] + 7 and right.region.width == widths[1] - 7
        before = gpu.region.height
        await _drag(pilot, resources.region.x + 8, resources.region.bottom - 1, dy=2)
        assert gpu.region.height == before - 2 and gpu.max_scroll_y > 0
        await _wheel(pilot, gpu)
        assert gpu.scroll_y > 0
        await _drag(pilot, 12, log.region.y, dy=-4)
        assert top.region.height == heights[0] - 4 and log.region.height == heights[1] + 4
        assert gpu.region.bottom == log.region.y
        await pilot.press("equals_sign")
        await pilot.pause()
        assert (job.region.width, right.region.width) == widths
        assert (top.region.height, log.region.height) == heights
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        compact = screen.query_one("#summary-compact")
        h = compact.region.height
        await _drag(pilot, 4, compact.region.bottom - 1, dy=-2)
        assert compact.region.height == h - 2 and compact.max_scroll_y > 0
        assert len(svc.sessions) == 1


async def test_steps_and_notes_are_reachable_in_short_terminal(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(76, 20)) as pilot:
        app.open_job(JobKey("k2", "2330539"))
        await pilot.pause(0.2)
        screen = app.screen
        screen.query_one(TabbedContent).active = "steps"
        detail = screen.detail
        assert detail is not None
        steps = tuple(dataclasses.replace(detail.steps[0], step_id=f"step-{i}") for i in range(32))
        screen.detail = dataclasses.replace(detail, steps=steps)
        screen.refresh_data(None)
        table = screen.query_one("#steps-table", DataTable)
        table.focus()
        await pilot.pause()
        await pilot.press("end")
        await pilot.pause()
        assert table.cursor_row == 31 and any("step-31" in x for x in _visible(app))
        why = screen.query_one("#why")
        assert why.region.y < app.size.height - 1
        h = why.region.height
        await _drag(pilot, 20, why.region.y, dy=-2)
        assert why.region.height == h + 2
        assert table.region.bottom == why.region.y
        await pilot.press("tab", "end")
        assert app.focused is why


async def test_account_wheel_drag_and_keyboard_reveal(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_account("k2")
        await pilot.pause(0.3)
        screen = app.screen
        assert isinstance(screen, AccountScreen)
        box = screen.query_one("#acct-boxes")
        divider = next(i for i, row in enumerate(_visible(app)) if "Where it went" in row)
        await _wheel(pilot, box, divider - box.region.y + 2)
        assert screen.box_offset["k2"] == 1
        await _wheel(pilot, box, divider - box.region.y + 2, up=True)
        assert screen.box_offset["k2"] == 0
        await _drag(pilot, 8, divider, dy=-2)
        assert "Where it went" in _visible(app)[divider - 2]
        await pilot.press("equals_sign")
        assert "Where it went" in _visible(app)[divider]
        await pilot.resize_terminal(60, 16)
        await pilot.pause()
        await pilot.press("pagedown", "end")
        await pilot.pause()
        assert screen.box_offset["k2"] > 0 and any("│▶" in line for line in _visible(app))
        await pilot.press("home")
        await pilot.pause()
        assert any("│▶" in line for line in _visible(app))


async def test_action_menu_shows_its_last_option_without_executing(make_app: Any) -> None:
    app, svc = make_app()
    specs = [ActionSpec(f"x{i}", f"choice-{i:02}", True, True) for i in range(30)]
    async with app.run_test(size=(60, 16)) as pilot:
        app.push_screen(ActionMenuScreen(specs, 1))
        await pilot.pause()
        menu = app.screen.query_one(OptionList)
        await pilot.press("end")
        await pilot.pause()
        assert menu.highlighted == 29 and any("choice-29" in line for line in _visible(app))
        await pilot.resize_terminal(130, 40)
        await pilot.pause()
        await pilot.resize_terminal(60, 16)
        await pilot.pause()
        assert menu.highlighted == 29 and any("choice-29" in line for line in _visible(app))
        await pilot.press("escape")
        assert not svc.called("execute")


async def test_scrolling_an_action_off_screen_clears_its_enter_target(make_app: Any) -> None:
    app, svc = make_app()
    specs = [ActionSpec(f"x{i}", f"choice-{i:02}", True, True) for i in range(32)]
    picked = []
    async with app.run_test(size=(60, 16)) as pilot:
        screen = ActionMenuScreen(specs, 1)
        app.push_screen(screen, picked.append)
        await pilot.pause()
        menu = screen.query_one(OptionList)
        assert menu.highlighted == 0
        await _wheel(pilot, menu)
        assert menu.highlighted is None and "choice-00" not in "\n".join(_visible(app))
        await pilot.press("enter")
        assert app.screen is screen and not picked
        await pilot.press("down")
        assert menu.highlighted == menu.scroll_offset.y > 0
        target = menu.highlighted_option.id
        await pilot.press("enter")
        await pilot.pause()
        assert picked == [target] and not svc.called("execute")


async def test_workstation_gpu_click_uses_scrolled_row(make_app: Any) -> None:
    app, svc = make_app()
    state = svc.store.hosts["labstation"]
    sample = state.snapshot.gpus[0]
    state.snapshot = dataclasses.replace(state.snapshot, gpus=tuple(dataclasses.replace(sample, index=i)
                                                                  for i in range(20)))
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_open_host("labstation")
        await pilot.pause()
        screen = app.screen
        gpus = screen.query_one("#gpu-panel", TextPane)
        info = screen.query_one("#host-box")
        before = gpus.region.height
        await _drag(pilot, 9, gpus.region.bottom - 1, dy=-3)
        assert gpus.region.height == before - 3 and info.region.y == gpus.region.bottom
        await _wheel(pilot, gpus)
        assert gpus.scroll_y > 0
        await pilot.click(gpus, offset=(6, 1))    # pinned headings cannot select a GPU
        await pilot.pause()
        assert screen.gpu is None
        gpus.focus()
        await pilot.press("end")
        await pilot.pause()
        assert "19" in _visible(app)[gpus.region.bottom - 2]
        await pilot.click(gpus, offset=(6, gpus.region.height - 2))
        await pilot.pause()
        assert screen.gpu == 19 and app.focused.id == "procs"
        assert gpus.scroll_y == gpus.max_scroll_y


async def test_preview_scroll_keeps_handle_and_resets_on_new_selection(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.press("tab")
        table = app.screen.query_one(JobTable)
        job = table.current_row()
        svc.put_job(dataclasses.replace(job, hints=tuple(f"hint number {i}" for i in range(18))))
        app.screen.refresh_data(None)
        await pilot.pause()
        pane = app.screen.query_one("#preview", TextPane)
        assert pane.max_scroll_y > 0 and job.key.label in _visible(app)[pane.region.y]
        await _wheel(pilot, pane)
        assert pane.scroll_y > 0 and app.focused is table
        await pilot.press("shift+pagedown", "shift+pagedown", "shift+pagedown")
        await pilot.pause()
        assert pane.scroll_y == pane.max_scroll_y and "hint number 17" in "\n".join(_visible(app))
        assert job.key.label in _visible(app)[pane.region.y]
        app.screen.refresh_time()
        await pilot.pause()
        assert pane.scroll_y == pane.max_scroll_y
        await pilot.press("down")
        await pilot.pause()
        assert pane.scroll_y == 0 and table.current_row().key != job.key


async def test_action_log_keeps_every_returned_stderr_line(make_app: Any) -> None:
    from runfleet.models import ActionResult
    from runfleet.ui.screens.action_menu import ActionLogScreen

    app, svc = make_app()
    async with app.run_test(size=(60, 16)) as pilot:
        stderr = "\n".join(f"issue {i}" for i in range(42))
        app.push_screen(ActionLogScreen([ActionResult("example", JobKey("k2", "9"), False, "err", stderr=stderr)]))
        await pilot.pause()
        await pilot.press("end")
        await pilot.pause()
        assert "issue 41" in "\n".join(_visible(app))


async def test_fleet_scrolls_past_400_jobs_and_opens_the_visible_row(make_app: Any) -> None:
    from runfleet.models import JobState
    from runfleet.ui.widgets.host_card import HostCard
    from tests.ui.fakes import slurm_job

    app, svc = make_app()
    state = svc.store.hosts["k2"]
    jobs = [slurm_job("k2", str(100000 + i), f"large-{i}", JobState.PENDING) for i in range(409)]
    state.snapshot = dataclasses.replace(state.snapshot, jobs={j.key.id: j for j in jobs})
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause()
        card = next(c for c in app.screen.query(HostCard) if c.host == "k2")
        card.focus()
        await pilot.press("end")
        await pilot.pause()
        rows = card.shown_lines()
        keys = [k for k in card.row_keys if k]
        assert len(keys) == len(jobs) and max(rows) >= 408
        last = max(i for i, k in enumerate(card.row_keys) if k)
        assert last in rows
        app.screen.refresh_time()
        await pilot.pause()
        assert last in card.shown_lines()
        await pilot.click(card, offset=(8, card.shown_lines().index(last) + 1))
        await pilot.pause()
        assert app.screen.key == keys[-1]


async def test_expand_workstation_through_single_line_and_keep_procs_visible(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_open_host("labstation")
        await pilot.pause()
        group = app.screen.query_one("#ws-layout", Split)
        gpus, host, procs, conn = group.panes
        before = [w.region.height for w in group.panes]
        await _drag(pilot, 12, gpus.region.bottom - 1, dy=4)
        assert [w.region.height for w in group.panes] == [before[0] + 4, before[1], before[2] - 4, before[3]]
        assert app.focused.id == "procs"
        await _drag(pilot, 12, gpus.region.bottom - 1, dy=app.size.height - gpus.region.bottom - 1)
        assert procs.region.height == group.minimum[procs.id] and conn.region.bottom < app.size.height


async def test_help_pages_from_search_input_and_gpu_notes_resize(make_app: Any) -> None:
    app, svc = make_app()
    async with app.run_test(size=(85, 20)) as pilot:
        await pilot.press("tab", "tab")
        table = app.screen.query_one("#gpus-table")
        info = app.screen.query_one("#gpus-info")
        before = table.region.height
        await _drag(pilot, 6, info.region.y, dy=-3)
        assert table.region.height == before - 3 and app.focused is table
        await pilot.press("equals_sign")
        await pilot.pause()
        assert table.region.height == before
        await pilot.press("question_mark")
        await pilot.pause()
        panel = app.screen.query_one("#help-scroll")
        await pilot.press("pagedown")
        await pilot.pause()
        assert panel.scroll_y > 0
        await pilot.press("pageup")
        await pilot.pause()
        assert panel.scroll_y == 0


async def test_scrolled_nodes_and_partitions_survive_refresh(make_app: Any) -> None:
    from runfleet.ui.widgets.node_table import PartitionTable

    app, svc = make_app()
    state = svc.store.hosts["k2"]
    node = next(n for n in state.snapshot.nodes if n.name == "n-31-01")
    part = state.snapshot.partitions[0]
    nodes = tuple(dataclasses.replace(node, name=f"host-{i:02}") for i in range(40))
    parts = (part,) + tuple(dataclasses.replace(part, name=f"part-{i:02}") for i in range(25))
    state.snapshot = dataclasses.replace(state.snapshot, nodes=nodes, partitions=parts)
    async with app.run_test(size=(120, 42)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        partitions = app.screen.query_one(PartitionTable)
        table = app.screen.query_one(NodeTable)
        await _wheel(pilot, partitions)
        await _wheel(pilot, table)
        assert partitions.scroll_y > 0 and table.scroll_y > 0
        before = partitions.scroll_y, table.scroll_y
        # The controller has new counts. Both tables still have the same selected row.
        state.snapshot = dataclasses.replace(state.snapshot, partitions=(dataclasses.replace(part, nodes=40),
                                                                          *parts[1:]))
        app.screen.refresh_data(None)
        await pilot.pause()
        assert (partitions.scroll_y, table.scroll_y) == before
        await pilot.press("end")
        await pilot.pause()
        assert table.cursor_key == "host-39" and any("host-39" in line for line in _visible(app))
        await pilot.press("home")
        await pilot.pause()
        assert table.cursor_key == "host-00" and table.scroll_y == 0


async def test_shrinking_jobs_keeps_keyboard_selection_visible(make_app: Any) -> None:
    app, _svc = make_app()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.press("tab", "end")
        await pilot.pause()
        table = app.screen.query_one(JobTable)
        preview = app.screen.query_one("#preview")
        key = table.cursor_key
        assert table.cursor_row == table.row_count - 1
        await _drag(pilot, 8, preview.region.y, dy=-5)
        assert table.cursor_key == key and table.scroll_y == table.max_scroll_y
        assert app.focused is table


async def test_lost_mouse_release_and_hover_only_on_boundary(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(135, 42)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        nodes = app.screen.query_one("#nodes-box")
        box = app.screen.query_one("#onnode-box")
        x, y = 16, nodes.region.bottom - 1
        await pilot.hover(offset=(x, y))
        await pilot.pause()
        assert box.has_class("-resize-edge")
        await pilot.mouse_down(offset=(x, y))
        await pilot._post_mouse_events([events.MouseMove], None, offset=(x, y - 2), button=1)
        await pilot._post_mouse_events([events.MouseMove], None, offset=(x, y - 4), button=0)
        await pilot.pause()
        assert app.mouse_captured is None
        assert nodes.region.bottom - 1 == y - 2
        await pilot.hover(offset=(x, y - 5))
        await pilot.pause()
        assert not box.has_class("-resize-edge")
        assert nodes.region.bottom - 1 == y - 2


async def test_following_log_stays_at_tail_across_divider_drag(make_app: Any) -> None:
    from runfleet.core.service import LogUpdate
    from runfleet.ui.widgets.log_view import LogView

    app, svc = make_app()
    async with app.run_test(size=(120, 40)) as pilot:
        app.open_job(JobKey("k2", "2332861"))
        await pilot.pause(0.2)
        view = app.screen.query_one("#summary-log", LogView)
        view.apply(LogUpdate(lines=tuple(f"entry {i}" for i in range(50))))
        await pilot.pause()
        assert view.follow and view.richlog.scroll_y == view.richlog.max_scroll_y
        await _drag(pilot, 9, view.region.y, dy=5)
        assert view.follow and view.richlog.scroll_y == view.richlog.max_scroll_y
        await _wheel(pilot, view.richlog, up=True)
        assert not view.follow
        await _drag(pilot, 9, view.region.y, dy=2)
        assert not view.follow and view.richlog.scroll_y < view.richlog.max_scroll_y


async def test_arrivals_above_the_occupant_viewport_preserve_the_job(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        pane = app.screen.query_one("#onnode-box", TextPane)
        await _wheel(pilot, pane)
        old = _visible(app)[pane.region.y + 2]
        previous = pane.scroll_y
        state = svc.store.hosts["k2"]
        snap = state.snapshot
        newcomer = _job("800000", "arriving", 1, 0)
        nodes = tuple(dataclasses.replace(n, jobs=(newcomer, *n.jobs)) if n.name == "n-31-01" else n
                      for n in snap.nodes)
        state.snapshot = dataclasses.replace(snap, nodes=nodes)
        app.screen.refresh_data(None)
        await pilot.pause()
        assert pane.scroll_y == previous + 1 and _visible(app)[pane.region.y + 2] == old
        await pilot.click(pane, offset=(6, 2))
        await pilot.press("home")
        await pilot.pause()
        assert app.focused is pane and "800000" in _visible(app)[pane.region.y + 2]


async def test_gpu_keyboard_navigation_reveals_selected_row(make_app: Any) -> None:
    app, svc = make_app()
    state = svc.store.hosts["labstation"]
    sample = state.snapshot.gpus[0]
    state.snapshot = dataclasses.replace(state.snapshot, gpus=tuple(dataclasses.replace(sample, index=i)
                                                                  for i in range(20)))
    async with app.run_test(size=(120, 38)) as pilot:
        app.action_open_host("labstation")
        await pilot.pause()
        gpus = app.screen.query_one("#gpu-panel", TextPane)
        await pilot.press("left_square_bracket")    # all -> last GPU
        await pilot.pause()
        assert app.screen.gpu == 19 and "▸19" in _visible(app)[gpus.region.bottom - 2]
        await _wheel(pilot, gpus, up=True)
        before = gpus.scroll_y
        app.screen.refresh_data(None)
        await pilot.pause()
        assert gpus.scroll_y == before < gpus.max_scroll_y
        await pilot.press("right_square_bracket", "right_square_bracket")
        await pilot.pause()
        assert app.screen.gpu == 0 and "▸ 0" in _visible(app)[gpus.region.y + 2]


async def test_returning_divider_to_start_keeps_auto_layout(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(137, 44)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        split = app.screen.query_one("#cluster-layout", Split)
        before = [pane.region.height for pane in split.panes]
        x, y = 8, split.panes[1].region.bottom - 1
        await pilot.mouse_down(offset=(x, y))
        await pilot._post_mouse_events([events.MouseMove], None, offset=(x, y - 2), button=1)
        await pilot.pause()
        assert split.custom
        await pilot.mouse_up(offset=(x, y))
        await pilot.pause()
        assert not split.custom and not app.ui_state.get("pane_sizes")
        assert [pane.region.height for pane in split.panes] == before
        _busy_node(svc, 2)
        app.screen.refresh_data(None)
        await pilot.pause()
        assert split.panes[2].region.height < before[2]


async def test_short_page_does_not_rescale_the_drag_on_poll_or_reopen(make_app: Any) -> None:
    app, svc = make_app()
    _busy_node(svc)
    async with app.run_test(size=(80, 24)) as pilot:
        app.action_open_host("k2")
        await pilot.pause()
        split = app.screen.query_one("#cluster-layout", Split)
        assert split.max_scroll_y > 0
        nodes = split.panes[1]
        before = nodes.region.height
        await _drag(pilot, 10, nodes.region.bottom - 1, dy=2)
        expected = [pane.region.height for pane in split.panes]
        assert expected[1] == before + 2
        app.screen.refresh_data(None)
        await pilot.pause()
        assert [pane.region.height for pane in split.panes] == expected
        await pilot.press("escape")
        app.action_open_host("k2")
        await pilot.pause()
        reopened = app.screen.query_one("#cluster-layout", Split)
        assert [pane.region.height for pane in reopened.panes] == expected


async def test_free_gpu_dialog_scrolls_one_very_large_partition(make_app: Any) -> None:
    from runfleet.ui.fleet_layout import FreeSpot
    from runfleet.ui.screens.free_gpus import FreeGpusScreen

    app, _svc = make_app()
    nodes = tuple((f"node-{i:03}", 1, 4) for i in range(100))
    spot = FreeSpot("gpu", "GPU", "k2", "work", 100, 400, nodes=nodes)
    async with app.run_test(size=(76, 20)) as pilot:
        screen = FreeGpusScreen([spot], ["gpu"])
        app.push_screen(screen)
        await pilot.pause()
        menu = screen.query_one(OptionList)
        assert menu.max_scroll_y > 0 and "node-000" in "\n".join(_visible(app))
        await _wheel(pilot, menu)
        before = menu.scroll_y
        assert before > 0
        await pilot.press("pagedown")
        await pilot.pause()
        assert menu.scroll_y > before
        await pilot.resize_terminal(60, 16)
        await pilot.press("end")
        await pilot.pause()
        assert "node-099" in "\n".join(_visible(app))
        await pilot.press("home")
        await pilot.pause()
        assert "node-000" in "\n".join(_visible(app))


async def test_free_gpu_paging_opens_the_partition_currently_in_view(make_app: Any) -> None:
    from runfleet.ui.fleet_layout import FreeSpot
    from runfleet.ui.screens.free_gpus import FreeGpusScreen

    app, _svc = make_app()
    spots = [FreeSpot("a", "A", host, "part", n, 4 * n, nodes=tuple((f"{host}-{i}", 1, 4) for i in range(n)))
             for host, n in [("first", 87), ("second", 63), ("third", 5)]]
    picked = []
    async with app.run_test(size=(60, 16)) as pilot:
        screen = FreeGpusScreen(spots, ["a"])
        app.push_screen(screen, picked.append)
        await pilot.pause()
        menu = screen.query_one(OptionList)
        await pilot.press("home", "pageup")
        assert menu.highlighted_option.id == "0"  # skip the disabled GPU type header
        await pilot.press("pagedown", "pagedown", "pagedown", "pagedown")
        await pilot.pause()
        cells = "\n".join(_visible(app))
        assert "second-" in cells and "first-" not in cells
        assert menu.highlighted_option.id == "1"
        await pilot.press("end")
        assert menu.highlighted_option.id == "2"
        await pilot.resize_terminal(170, 55)
        await pilot.pause()
        await pilot.resize_terminal(60, 16)
        await pilot.pause()
        assert menu.highlighted_option.id == "2" and "third-" in "\n".join(_visible(app))
        await pilot.press("pageup")
        assert menu.highlighted_option.id == "1"
        await pilot.press("enter")
        await pilot.pause()
        assert picked[0].host == "second"


async def test_compact_fleet_card_scrolls_all_workstation_gpus(make_app: Any) -> None:
    from runfleet.ui.widgets.host_card import HostCard

    app, svc = make_app()
    state = svc.store.hosts["labstation"]
    sample = state.snapshot.gpus[0]
    state.snapshot = dataclasses.replace(state.snapshot, gpus=tuple(dataclasses.replace(sample, index=i)
                                                                  for i in range(20)))
    async with app.run_test(size=(100, 30)) as pilot:
        card = next(c for c in app.screen.query(HostCard) if c.host == "labstation")
        card.focus()
        await pilot.pause()
        assert card.scrollable and 19 not in card.shown_lines()
        await _wheel(pilot, card)
        assert min(card.shown_lines()) > 0
        await pilot.press("end")
        await pilot.pause()
        assert 19 in card.shown_lines() and len(card.lines) - 1 in card.shown_lines()
        await pilot.press("home")
        await pilot.pause()
        assert 0 in card.shown_lines()


async def test_activity_panel_can_reach_and_open_older_jobs_without_moving_focus(make_app: Any) -> None:
    from runfleet.models import JobState
    from runfleet.ui.widgets.fleet_panel import FleetPanel
    from tests.ui.fakes import slurm_job

    app, svc = make_app()
    state = svc.store.hosts["k2"]
    jobs = [slurm_job("k2", str(100000 + i), f"finished-{i}", JobState.COMPLETED, ended_ago=i + 1)
            for i in range(215)]
    state.snapshot = dataclasses.replace(state.snapshot, jobs={job.key.id: job for job in jobs})
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause()
        focus = app.focused
        panel = app.screen.query_one(FleetPanel)
        assert panel.scrollable and jobs[-1].key in panel.row_keys
        before = panel.shown_lines()
        await pilot.press("shift+pagedown")
        assert panel.shown_lines() != before and app.focused is focus
        await pilot.press("shift+home")
        assert panel.shown_lines() == before
        await pilot.press("shift+end")
        app.screen.refresh_time()
        await pilot.pause()
        last = panel.row_keys.index(jobs[-1].key)
        assert last in panel.shown_lines() and app.focused is focus
        y = panel.shown_lines().index(last) + 1
        assert "finished-214" in _visible(app)[panel.region.y + y]
        await pilot.click(panel, offset=(8, y))
        await pilot.pause()
        assert app.screen.key == jobs[-1].key


async def test_compact_fleet_dividers_resize_without_affecting_roomy_cards(make_app: Any) -> None:
    from runfleet.ui.widgets.fleet_view import FleetView
    from runfleet.ui.widgets.host_card import HostCard

    app, _svc = make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = app.screen.query_one(FleetView)
        first, second, below = list(view.query(HostCard))[:3]
        assert view.plan is not None and view.plan.tier == 0
        heights = first.region.height, below.region.height
        widths = first.region.width, second.region.width
        await _drag(pilot, 10, first.region.bottom - 1, dy=-2)
        assert (first.region.height, below.region.height) == (heights[0] - 2, heights[1] + 2)
        assert first.scrollable
        await _wheel(pilot, first)
        assert min(first.shown_lines()) > 0
        await _drag(pilot, first.region.right - 1, first.region.y + 1, dx=4)
        assert (first.region.width, second.region.width) == (widths[0] + 4, widths[1] - 4)
        assert app.ui_state["fleet_compact_sizes"] and not app.ui_state["fleet_sizes"]
        await pilot.resize_terminal(172, 62)
        await pilot.pause()
        assert view.plan.tier == 1 and view.plan.sizing == "default"
        await pilot.resize_terminal(100, 30)
        await pilot.pause()
        assert first.region.height == heights[0] - 2 and first.region.width == widths[0] + 4
        await pilot.press("equals_sign")
        await pilot.pause()
        assert first.region.height == heights[0] and first.region.width == widths[0]
        assert not app.ui_state["fleet_compact_sizes"]
        # A terminal can send the final position only on release.
        edge = first.region.bottom - 1
        await pilot.mouse_down(offset=(10, edge))
        await pilot.mouse_up(offset=(10, edge - 1))
        await pilot.pause()
        assert first.region.height == heights[0] - 1


async def test_fleet_resize_during_drag_preserves_the_original_grid(make_app: Any) -> None:
    from runfleet.ui.widgets.host_card import HostCard

    app, _svc = make_app()
    async with app.run_test(size=(172, 62)) as pilot:
        await pilot.pause()
        first = app.screen.query(HostCard).first()
        height = first.region.height
        edge = first.region.bottom - 1
        await pilot.mouse_down(offset=(10, edge))
        await pilot._post_mouse_events([events.MouseMove], None, offset=(10, edge - 2), button=1)
        await pilot.pause()
        assert first.region.height == height - 2
        await pilot.resize_terminal(100, 30)
        await pilot.pause()
        assert app.mouse_captured is None
        await pilot.mouse_up(offset=(10, 9))
        await pilot.resize_terminal(172, 62)
        await pilot.pause()
        assert first.region.height == height - 2


async def test_job_tabs_can_change_after_dragging_and_focusing_the_process_table(make_app: Any) -> None:
    app, _svc = make_app()
    async with app.run_test(size=(120, 35)) as pilot:
        app.open_job(JobKey("vega", "723954"))
        await pilot.pause(0.2)
        tabs = app.screen.query_one(TabbedContent)
        await pilot.press("right_square_bracket")
        await pilot.pause(0.3)
        assert tabs.active == "gpu"
        live = app.screen.query_one("#attach-box", TextPane)
        height = live.region.height
        await _drag(pilot, 12, live.region.bottom, dy=-3)
        assert live.region.height == height - 3 and live.max_scroll_y > 0
        await _wheel(pilot, live)
        top = live.scroll_y
        app.screen.refresh_time()
        await pilot.pause()
        assert live.scroll_y == top > 0
        await pilot.click(live, offset=(6, 1))
        assert app.focused is live
        await pilot.press("right_square_bracket")
        assert tabs.active == "logs"
        await pilot.press("right_square_bracket", "right_square_bracket")
        await pilot.pause(0.3)
        assert tabs.active == "procs"
        table = app.screen.query_one("#procs-table", DataTable)
        focus, before = app.focused, table.region.height
        await _drag(pilot, 15, table.region.y, dy=3)
        assert app.focused is focus and table.region.height == before - 3
        await pilot.click(table, offset=(6, 2))
        assert app.focused is table
        await pilot.press("left_square_bracket")
        assert tabs.active == "steps"
        await pilot.press("left_square_bracket", "left_square_bracket")
        await pilot.pause(0.3)
        assert tabs.active == "gpu" and live.region.height == height - 3
        assert live.scroll_y == min(top, live.max_scroll_y)
