"""Place the T2's collision spheres by hand, in the browser.

``python sphere_editor.py [--link trunk] [--pose default] [--port 8080]`` opens http://127.0.0.1:<port>: the robot's
meshes with every sphere of ``t2_spheres_source.yml`` over them. Pick a link, click one of its spheres (or step through
them), drag it by its arrows, set its size with the slider or type its centre, add and delete. Undo (the button, or
Ctrl-Z) takes back one action at a time. Save writes the file and regenerates the planner's files
(``build_planner_model.py``).

Left and right always hold the same spheres. A sphere on a midline link (trunk, head, waist) either sits on the
middle (y = 0) and stays there, or has a twin on the other side that follows it; "split" turns a middle sphere into such
a pair and "merge" turns a pair back into one. A left link is edited freely and its right link shows the mirror.

It runs on the CPU, and needs Booster's meshes (``sphere_tools.py``).
"""

import argparse
import copy
import importlib.util
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sphere_tools", HERE / "sphere_tools.py")
tools = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tools)
build = tools.build

HEADER = """\
# The T2's collision spheres, hand-kept: the only file a person writes spheres in. It holds the midline links and the
# left-side links; build_planner_model.py mirrors each left link onto its right link and writes t2_31dof_spheres.yml.
# Centres and radii are in metres, in the link's own frame. Each link's comment says where its spheres came from:
# "fitter" (cuRobo's sphere fitter, sphere_tools.py draft) or "hand" (placed by hand from the picture).
collision_spheres:
"""
SKIPS = """\
# Link pairs to skip in self-collision beyond the generator's own rules (a link and the nearest sphere-holding link
# above it, two links of one hand, a held object and its hand). Each needs a reason, and also covers its left-right
# twin.
self_collision_extra_ignore:"""
PAIR_MIN = 0.001  # m: a paired sphere stays at least this far off the middle, so it never lands on its twin
UNDO_JOIN = 1.0  # s: changes under one name closer together than this are one action (a slider sends many values)
RADIUS_MIN_MM = 5.0  # the radius slider's lower end; the box beside it can be typed below it


class Spheres:
    """The hand-kept spheres being edited: ``rows[link]`` is a list of ``[x, y, z, radius]`` in metres, for midline and
    left links. Every change keeps a midline link its own mirror about y = 0."""

    def __init__(self, path: Path):
        self.path = Path(path)
        text = self.path.read_text()
        data = yaml.safe_load(text) or {}
        self.rows = {link: [[*(float(v) for v in s["center"]), float(s["radius"])] for s in rows or []]
                     for link, rows in (data.get("collision_spheres") or {}).items()}
        self.extra = data.get("self_collision_extra_ignore") or []
        self.comments = dict(re.findall(r"^  (\w+):[^#\n]*#[ \t]*(.*)$", text, flags=re.M))
        self.edited = set()
        self._undo, self._last = [], (None, 0.0)  # the spheres before each action; the last checkpoint's name and time

    def checkpoint(self, action: str, within: float = UNDO_JOIN) -> None:
        """Remember the spheres as they are, before a change, so ``undo`` can bring them back. Checkpoints under one
        ``action`` name less than ``within`` seconds apart are one action: a drag or a slider sends many changes."""
        now = time.monotonic()
        if action != self._last[0] or now - self._last[1] > within:
            self._undo.append((copy.deepcopy(self.rows), set(self.edited)))
        self._last = (action, now)

    def undo(self) -> bool:
        """Take the last action back. False when there is none."""
        if not self._undo:
            return False
        self.rows, self.edited = self._undo.pop()
        self._last = (None, 0.0)
        return True

    def twin(self, link: str, i: int):
        """The index of sphere ``i``'s mirror twin on a midline link; None for a sphere on the middle or a left link."""
        if link not in build.MIDLINE or abs(self.rows[link][i][1]) < 1e-9:
            return None
        x, y, z, r = self.rows[link][i]
        for j, other in enumerate(self.rows[link]):
            if j != i and max(abs(other[0] - x), abs(other[1] + y), abs(other[2] - z), abs(other[3] - r)) < 1e-6:
                return j
        raise ValueError(f"{link}: sphere {i} has no mirror twin; the file is not symmetric about y = 0")

    def move(self, link: str, i: int, centre) -> None:
        """Put sphere ``i``'s centre at ``centre``. A middle sphere keeps y = 0; a twin follows on the other side."""
        j = self.twin(link, i)
        x, y, z = (round(float(v), 4) + 0.0 for v in centre)
        if link in build.MIDLINE:
            if j is None:
                y = 0.0
            elif abs(y) < PAIR_MIN:
                y = PAIR_MIN if self.rows[link][i][1] > 0 else -PAIR_MIN
        self.rows[link][i][:3] = [x, y, z]
        if j is not None:
            self.rows[link][j][:3] = [x, -y, z]
        self.edited.add(link)

    def resize(self, link: str, i: int, radius: float) -> None:
        """Give sphere ``i``, and its twin, the radius ``radius``."""
        if not radius > 0:
            raise ValueError(f"{link}: a radius must be positive, got {radius}")
        for k in {i, self.twin(link, i)} - {None}:
            self.rows[link][k][3] = round(float(radius), 4)
        self.edited.add(link)

    def add(self, link: str, centre=(0.0, 0.0, 0.0), radius: float = 0.03) -> int:
        """Add a sphere (on the middle, for a midline link) and return its index."""
        self.rows.setdefault(link, []).append([0.0, 0.0, 0.0, round(float(radius), 4)])
        self.move(link, len(self.rows[link]) - 1, centre)
        return len(self.rows[link]) - 1

    def split(self, link: str, i: int, offset: float = 0.02) -> tuple:
        """Turn the middle sphere ``i`` of a midline link into a pair ``offset`` either side; returns both indices."""
        if link not in build.MIDLINE or self.twin(link, i) is not None:
            raise ValueError(f"{link}: only a sphere on the middle of a midline link can be split into a pair")
        x, _, z, r = self.rows[link][i]
        self.rows[link][i][1] = float(offset)
        self.rows[link].append([x, -float(offset), z, r])
        self.edited.add(link)
        return i, len(self.rows[link]) - 1

    def merge(self, link: str, i: int) -> int:
        """Turn the pair of sphere ``i`` back into one sphere on the middle; returns its index."""
        j = self.twin(link, i)
        if j is None:
            raise ValueError(f"{link}: sphere {i} is not one of a pair")
        self.rows[link][i][1] = 0.0
        del self.rows[link][j]
        self.edited.add(link)
        return i - (j < i)

    def delete(self, link: str, i: int) -> None:
        """Remove sphere ``i``, with its twin."""
        for k in sorted({i, self.twin(link, i)} - {None}, reverse=True):
            del self.rows[link][k]
        self.edited.add(link)

    def source(self) -> dict:
        """The spheres as ``build_planner_model.mirror_spheres`` takes them."""
        return {link: [{"center": row[:3], "radius": row[3]} for row in rows] for link, rows in self.rows.items()}

    def save(self) -> None:
        """Write the file: links in the generator's order, each with its comment (an edited link is marked "hand")."""
        text = HEADER
        for link in [k for k in build.LINKS if k in self.rows]:
            comment = self.comments.get(link, "hand")
            if link in self.edited and not comment.startswith("hand"):
                comment = "hand"
            text += f"  {link}:{'' if self.rows[link] else ' []'}  # {comment}\n"
            for x, y, z, r in self.rows[link]:
                text += f"  - {{center: [{x + 0.0}, {y + 0.0}, {z + 0.0}], radius: {r}}}\n"
        text += SKIPS + ("\n" if self.extra else " []\n")
        for entry in self.extra:
            text += f"- {{a: {entry['a']}, b: {entry['b']}, why: {json.dumps(entry['why'])}}}\n"
        self.path.write_text(text)


def typed_radius(millimetres: float):
    """The radius in metres for a value of the radius control, or None for one to ignore: typing in its box sends
    every value on the way (a 0 while the box is cleared, a 4 on the way to 45), and those are not radii to apply."""
    return millimetres / 1e3 if millimetres >= RADIUS_MIN_MM else None


def reporting(action, report):
    """``action`` as a control's handler that never fails quietly: a failure is printed in full to the terminal and
    passed to ``report`` in a line, so the editor says that its picture may no longer match the spheres."""
    def handler(event=None):
        try:
            action(event)
        except Exception as error:
            traceback.print_exc()
            report(f"**that did not work**: {type(error).__name__}: {error}")
    return handler


def marks(spheres: Spheres, name: str, link: str, i: int) -> tuple:
    """Which of link ``name``'s spheres to highlight when sphere ``i`` of ``link`` is selected: the picked one and its
    twin, each an index or None. ``i`` may be stale: after a delete it can point past the end, and then it means the
    last sphere."""
    count = len(spheres.rows.get(name, []))
    if name != link or not count:
        return None, None
    i = min(i, count - 1)
    return i, spheres.twin(name, i)


def edit(source: Path, port: int, pose_name: str, link: str) -> None:
    """Serve the editor until interrupted."""
    import viser

    spheres, pose = Spheres(source), tools.POSES[pose_name]
    fix = build.mirror_correction(tools._root())
    editable = [k for k in build.LINKS if not k.startswith("right_")]
    state = {"link": link if link in editable else "trunk", "i": 0, "busy": False, "action": 0}
    server = viser.ViserServer(host="127.0.0.1", port=port)
    focus = tools.link_pose(state["link"], pose)[:3, 3]  # start close to the selected link, seen from the front left
    server.initial_camera.position = tuple(focus + [1.1, 0.5, 0.35])
    server.initial_camera.look_at = tuple(focus + [0.05, 0.0, 0.05])
    robot = []
    for name in [e.get("name") for e in tools._root().findall("link")]:
        for k, mesh in enumerate(tools._visuals(name)):
            mesh.apply_transform(tools.link_pose(name, pose))
            robot.append(server.scene.add_mesh_simple(f"/robot/{name}/{k}", vertices=mesh.vertices, faces=mesh.faces,
                                                      color=(128, 132, 142)))
    drawn, gizmo = {}, [None]

    def safe(action):
        """A handler for a control: see ``reporting``; the report goes to the line under the save button."""
        return reporting(action, lambda text: setattr(saved, "content", text))

    def world(name: str, centre) -> np.ndarray:
        return (tools.link_pose(name, pose) @ [*centre, 1.0])[:3]

    def mirrored(name: str, centre) -> np.ndarray:
        """Where a left link's sphere lands on its right link, in the world."""
        right = build._twin(name)
        return world(right, fix[right] @ (np.array(centre) * [1.0, -1.0, 1.0]))

    def draw(name: str) -> None:
        """Redraw one editable link's spheres, and its right link's mirror of them."""
        for handle in sum(drawn.pop(name, ([], [])), []):
            handle.remove()
        own, mirror = [], []
        chosen_one, its_twin = marks(spheres, name, state["link"], state["i"])
        for i, (x, y, z, r) in enumerate(spheres.rows.get(name, [])):
            picked, mate = i == chosen_one, i == its_twin
            colour = (255, 140, 0) if picked else (255, 200, 60) if mate else (40, 110, 240)
            handle = server.scene.add_icosphere(f"/spheres/{name}/{i}", radius=r, color=colour, position=world(name, (x, y, z)),
                                                opacity=0.6 if picked or mate else 0.38)
            handle.on_click(safe(lambda _, name=name, i=i: select(name, i)))
            own.append(handle)
            if name.startswith("left_"):  # its right link shows the mirror, as the generator will write it
                mirror.append(server.scene.add_icosphere(
                    f"/spheres/{build._twin(name)}/{i}", radius=r, color=(120, 165, 240), opacity=0.3,
                    position=mirrored(name, (x, y, z))))
        drawn[name] = (own, mirror)

    def show() -> None:
        """Bring the controls and the arrows in line with the selected sphere."""
        name, rows = state["link"], spheres.rows.get(state["link"], [])
        state["busy"] = True
        if gizmo[0] is not None:
            gizmo[0].remove()
            gizmo[0] = None
        if rows:
            state["i"] = min(state["i"], len(rows) - 1)
            x, y, z, r = rows[state["i"]]
            centre.value, radius.value = (round(x * 1e3, 1), round(y * 1e3, 1), round(z * 1e3, 1)), round(r * 1e3, 1)
            gizmo[0] = server.scene.add_transform_controls("/arrows", scale=max(0.08, 1.6 * r), disable_rotations=True,
                                                           position=world(name, (x, y, z)))
            gizmo[0].on_update(safe(dragged))
            pair = spheres.twin(name, state["i"]) is not None
            which.content = (f"**{name}**: sphere {state['i'] + 1} of {len(rows)}"
                             + (", one of a pair" if pair else ", on the middle" if name in build.MIDLINE else ""))
        else:
            which.content = f"**{name}**: no spheres"
        total = sum(len(v) for v in build.mirror_spheres(spheres.source(), tools._root()).values())
        counts.content = f"{len(rows)} on this link, {total} on the robot"
        state["busy"] = False

    def select(name: str, i: int) -> None:
        i = max(min(i, len(spheres.rows.get(name, [])) - 1), 0)  # after a delete the old index may be past the end
        before, state["link"], state["i"] = state["link"], name, i
        state["busy"] = True
        chosen.value = name
        state["busy"] = False
        for k in {before, name}:
            draw(k)
        show()

    def place(xyz) -> None:
        """Move the selected sphere to ``xyz`` (the link's frame), then redraw its link."""
        name = state["link"]
        if spheres.rows.get(name):
            spheres.move(name, state["i"], xyz)
            draw(name)

    def started() -> int:
        """A new action begins (a drag, a button press): what follows is one step for undo."""
        state["action"] += 1
        return state["action"]

    def undo() -> None:
        if not spheres.undo():
            saved.content = "nothing to undo"
            return
        saved.content = "undone"
        for name in editable:
            draw(name)
        show()

    def dragged(event) -> None:
        if state["busy"] or gizmo[0] is None:
            return
        if getattr(event, "phase", None) == "start":
            started()
        name = state["link"]
        local = np.linalg.inv(tools.link_pose(name, pose)) @ [*gizmo[0].position, 1.0]
        spheres.checkpoint(f"drag {state['action']}", within=float("inf"))  # a whole drag is one step
        spheres.move(name, state["i"], local[:3])
        own, mirror = drawn[name]
        for k in {state["i"], spheres.twin(name, state["i"])} - {None}:  # only what moved, so a drag stays smooth
            own[k].position = world(name, spheres.rows[name][k][:3])
            if mirror:
                mirror[k].position = mirrored(name, spheres.rows[name][k][:3])
        x, y, z, _ = spheres.rows[name][state["i"]]
        state["busy"] = True
        centre.value = (round(x * 1e3, 1), round(y * 1e3, 1), round(z * 1e3, 1))
        state["busy"] = False

    with server.gui.add_folder("Sphere"):
        chosen = server.gui.add_dropdown("link", options=editable, initial_value=state["link"])
        which = server.gui.add_markdown("")
        step = server.gui.add_button_group("sphere", options=["previous", "next"])
        centre = server.gui.add_vector3("centre (mm)", initial_value=(0.0, 0.0, 0.0), step=1.0)
        radius = server.gui.add_slider("radius (mm)", min=RADIUS_MIN_MM, max=160.0, step=1.0, initial_value=30.0)
        add = server.gui.add_button("add a sphere")
        split = server.gui.add_button("split into a pair")
        merge = server.gui.add_button("merge the pair onto the middle")
        delete = server.gui.add_button("delete (with its twin)", color="red")
        back = server.gui.add_button("undo (Ctrl-Z)")
    with server.gui.add_folder("Model"):
        visible = server.gui.add_checkbox("show the robot", initial_value=True)
        counts = server.gui.add_markdown("")
        measure = server.gui.add_button("measure this link")
        measured = server.gui.add_markdown("")
        save = server.gui.add_button("save", color="green")
        saved = server.gui.add_markdown("")

    @chosen.on_update
    @safe
    def _(_):
        if not state["busy"]:
            select(chosen.value, 0)

    @visible.on_update
    @safe
    def _(_):
        for handle in robot:
            handle.visible = visible.value

    @step.on_click
    @safe
    def _(_):
        count = len(spheres.rows.get(state["link"], []))
        if count:
            select(state["link"], (state["i"] + (1 if step.value == "next" else -1)) % count)

    @centre.on_update
    @safe
    def _(_):
        if not state["busy"] and spheres.rows.get(state["link"]) and np.all(np.isfinite(centre.value)):
            spheres.checkpoint(f"centre {state['link']} {state['i']}")
            place(np.array(centre.value) / 1e3)
            show()

    @radius.on_update
    @safe
    def _(_):
        metres = typed_radius(radius.value)
        if not state["busy"] and spheres.rows.get(state["link"]) and metres is not None:
            spheres.checkpoint(f"radius {state['link']} {state['i']}")
            spheres.resize(state["link"], state["i"], metres)
            draw(state["link"])

    @add.on_click
    @safe
    def _(_):
        name, rows = state["link"], spheres.rows.get(state["link"], [])
        start = rows[state["i"]] if rows else [0.0, 0.0, 0.0, 0.03]  # beside the selected sphere, at its size
        spheres.checkpoint(f"press {started()}")
        select(name, spheres.add(name, (start[0], 0.0 if name in build.MIDLINE else start[1], start[2] + 0.03), start[3]))

    def change(action) -> None:
        spheres.checkpoint(f"press {started()}")
        try:
            result = action(state["link"], state["i"])
        except ValueError as error:
            spheres.undo()  # nothing changed: drop the step just remembered
            saved.content = str(error)
            return
        select(state["link"], result[0] if isinstance(result, tuple) else state["i"] if result is None else result)

    split.on_click(safe(lambda _: change(spheres.split)))
    merge.on_click(safe(lambda _: change(spheres.merge)))
    delete.on_click(safe(lambda _: change(spheres.delete) if spheres.rows.get(state["link"]) else None))
    back.on_click(safe(lambda _: undo()))
    try:  # viser marks its command palette, which carries the hotkeys, as experimental
        server.gui.add_command("undo", hotkey="Z", modifier="cmd/ctrl").on_trigger(safe(lambda _: undo()))
    except Exception as error:
        print(f"no Ctrl-Z ({type(error).__name__}: {error}); use the undo button", flush=True)

    @measure.on_click
    @safe
    def _(_):
        name = state["link"]
        everything = build.mirror_spheres(spheres.source(), tools._root())
        names = [name, build._twin(name)] if everything.get(name) or name in tools.bare(everything) else []
        gaps = tools.link_gaps(everything, links=names)
        out = tools.bulge(name, tools._rows(everything[name])) if everything.get(name) else 0.0
        measured.content = (f"the surface stands at most **{max(gaps.values(), default=0) * 1e3:.1f} mm** outside the "
                            f"spheres; the spheres stick out at most **{out * 1e3:.0f} mm**")

    @save.on_click
    @safe
    def _(_):
        spheres.save()
        try:
            if spheres.path.resolve() == build.SOURCE.resolve():
                build.main([])
        except ValueError as error:  # the file is written; the generator would not take it
            saved.content = f"saved {spheres.path.name}, but the planner's files were **not** rebuilt: {error}"
            return
        saved.content = f"saved {spheres.path.name} at {time.strftime('%H:%M:%S')}"

    for name in editable:
        draw(name)
    show()
    # The port viser really took: it moves on to the next one when the port asked for is busy.
    print(f"editor at http://127.0.0.1:{server.get_port()} (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:  # Ctrl-C is how the editor is stopped: no traceback for that
        print("editor stopped; the sphere file holds what was last saved", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=build.SOURCE, help="the sphere file to edit (default: this folder's)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--pose", choices=list(tools.POSES), default="default")
    parser.add_argument("--link", default="trunk", help="the link selected at the start")
    args = parser.parse_args(argv)
    edit(args.source, args.port, args.pose, args.link)


if __name__ == "__main__":
    main()
