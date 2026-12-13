"""Unit tests for cuRobo workarounds in _curobo_internals.py."""
import torch


def test_patches_are_installed_and_the_guard_names_a_changed_function(monkeypatch):
    """``import cutamp`` installed the patches: a URDF link with no inertial weighs nothing (test_robot_com.py checks
    the values), and one ``wp.Stream`` serves every launch on a CUDA stream. The source guard rejects a cuRobo whose
    pinned functions differ from v0.9.0's, naming the function."""
    import pytest
    import warp as wp
    from curobo._src.robot.parser.parser_urdf import UrdfRobotParser

    import cutamp._curobo_internals as ci

    assert hasattr(UrdfRobotParser.get_link_parameters, "__wrapped__")
    if torch.cuda.is_available():
        wp.init()  # cuRobo initializes warp before its first launch
        stream = torch.cuda.current_stream()
        assert wp.stream_from_torch(stream) is wp.stream_from_torch(stream)
    path = "curobo._src.util.warp:get_warp_device_stream"
    monkeypatch.setitem(ci._PINNED_SOURCES, path, "0" * 12)
    with pytest.raises(RuntimeError, match="get_warp_device_stream"):
        ci._check_curobo_sources()


def test_kernel_disk_cache_reuses_a_cubin_until_an_input_changes(tmp_path, monkeypatch):
    """A second compile of the same kernel loads the stored cubin and leaves its file alone; an edited header or a
    changed flag compiles afresh under a new key. An entry whose kernel doesn't load is compiled again and replaced, a
    header edited after the process took its digest isn't stored, and an unreadable file under an include path
    compiles uncached. The loaded cubin runs."""
    import pickle

    import cuda.core
    import pytest

    import cutamp._curobo_internals as ci

    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    device = cuda.core.Device()
    device.set_current()
    cache = tmp_path / "cache"
    monkeypatch.setattr(ci, "_KERNEL_CACHE_DIR", str(cache))
    inc = tmp_path / "inc"
    inc.mkdir()
    src = '#include "scale.cuh"\nextern "C" __global__ void scale(float* x) { x[threadIdx.x] *= SCALE; }\n'

    def compile_scale(factor, fresh_digest=True, **flags):
        (inc / "scale.cuh").write_text(f"#define SCALE {factor}f\n")
        if fresh_digest:
            ci._tree_digest.cache_clear()
        arch = "sm_%d%d" % torch.cuda.get_device_capability()
        options = cuda.core.ProgramOptions(arch=arch, include_path=[str(inc)], **flags)
        return cuda.core.Program(src, code_type="c++", options=options).compile("cubin", name_expressions=("scale",))

    def entries():
        return sorted(cache.glob("*.pkl"))

    compile_scale(2.0)
    (entry,) = entries()
    inode = entry.stat().st_ino
    mod = compile_scale(2.0)
    assert entries() == [entry] and entry.stat().st_ino == inode  # a hit rewrites nothing
    compile_scale(3.0)
    compile_scale(2.0, ftz=True)
    assert len(entries()) == 3  # the header and every flag are in the key
    entry.write_bytes(pickle.dumps((b"not a cubin", {})))  # unpickles; only loading its kernel fails
    compile_scale(2.0)
    assert len(entries()) == 3 and entry.stat().st_ino != inode  # compiled again and replaced
    compile_scale(4.0, fresh_digest=False, fma=False)  # the header changed under the process's digest of it
    assert len(entries()) == 3
    (inc / ".#scale.cuh").symlink_to(tmp_path / "gone")  # an editor's lock file: a dangling link
    compile_scale(5.0)
    assert len(entries()) == 3

    x = torch.ones(4, device="cuda")
    torch.cuda.synchronize()
    stream = device.create_stream()
    cuda.core.launch(stream, cuda.core.LaunchConfig(grid=1, block=4), mod.get_kernel("scale"), x.data_ptr())
    stream.sync()
    assert x.tolist() == [2.0] * 4


def test_reset_planner_skips_an_optimizer_with_no_captured_iterations():
    """An eager optimizer (no CUDA graphs) has no ``_opt_iters`` executor: reset_planner still resets the seeds and
    drops the carried iteration state, and resets the executor where one exists."""
    from types import SimpleNamespace

    import cutamp._curobo_internals as ci

    calls = []
    graph = SimpleNamespace(reset=lambda: calls.append("graph"))
    cores = [SimpleNamespace(_executors={}, _continuation_state=1, _iteration_state=2),
             SimpleNamespace(_executors={"_opt_iters": graph}, _continuation_state=1, _iteration_state=2)]
    optimizers = [SimpleNamespace(_core=core) for core in cores]
    planner = SimpleNamespace(reset_seed=lambda: calls.append("seed"),
                              trajopt_solver=SimpleNamespace(optimizer=SimpleNamespace(optimizers=optimizers)))
    ci.reset_planner(planner)
    assert calls == ["seed", "graph"]
    assert all(core._continuation_state is None and core._iteration_state is None for core in cores)


def test_set_rrt_draw_wraps_the_rrts_own_draw():
    """The RRT's growth samples become ``draw`` of cuRobo's own batch and of the query's starts, goals and step."""
    from types import SimpleNamespace

    import cutamp._curobo_internals as ci

    seen = []
    own = torch.arange(6.0).reshape(1, 2, 3)

    def original(batch_size, starts, goals, iteration):
        seen.append((batch_size, iteration))
        return own

    planner = SimpleNamespace(graph_planner=SimpleNamespace(_generate_proposal_batch=original))
    starts, goals = torch.zeros(1, 3), torch.ones(1, 3)
    ci.set_rrt_draw(planner, lambda uniform, s, g, step: uniform + s[:, None] + 10 * g[:, None] + step)
    out = planner.graph_planner._generate_proposal_batch(1, starts, goals, 4)
    torch.testing.assert_close(out, own + 14)
    assert seen == [(1, 4)]


def test_skip_pathless_rrt_skips_the_tries_after_a_call_with_no_path():
    """After an RRT call with no path on any lane, the same planning call's later seed requests return None without a
    search, which plan_cspace takes as a try to skip; the pathless call's own seeds still go to its try; calls that
    find a path are asked each time; a new planning call (a cleared record) asks again."""
    from types import SimpleNamespace

    from cutamp._curobo_internals import skip_pathless_rrt

    planner, found, asked = SimpleNamespace(_last_graph_call_telemetry=[]), [True], []

    def own(current_state, seed_config, goal_valid=None):
        asked.append(found[0])
        planner._last_graph_call_telemetry.append(SimpleNamespace(success=found[0]))
        return seed_config + len(asked)

    planner._get_graph_seed_trajectories = own
    skip_pathless_rrt(planner)
    goals = torch.ones(1, 2, 3)
    ask = lambda: planner._get_graph_seed_trajectories(None, goals)
    assert torch.equal(ask(), goals + 1) and torch.equal(ask(), goals + 2)
    found[0] = False
    assert torch.equal(ask(), goals + 3)  # the pathless call's own seeds: its try still solves from them
    assert ask() is None and ask() is None
    assert asked == [True, True, False]
    planner._last_graph_call_telemetry = []  # cuRobo's _reset_graph_telemetry, at the start of a planning call
    ask()
    assert asked == [True, True, False, False]



def test_the_self_collision_table_is_computed_once_per_distinct_input(monkeypatch):
    """cuRobo's sphere-pair table is a function of the spheres, the ignored pairs and the padding alone, and every
    stance's kinematics has the same: a build with inputs seen before computes nothing and gets its own equal copy;
    a changed input computes anew."""
    import dataclasses

    from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg as Table
    from curobo.types import DeviceCfg

    computed = []
    compute = Table.compute_sphere_pair_distance_with_link_pair_ignores
    monkeypatch.setattr(Table, "compute_sphere_pair_distance_with_link_pair_ignores",
                        staticmethod(lambda *a, **k: (computed.append(1), compute(*a, **k))[1]))
    spheres = torch.tensor([[0., 0., 0., .05], [.1, 0., 0., .05], [.3, 0., 0., .04], [.6, 0., 0., .03217]])

    def build(spheres, ignores={"a": ["b"]}):
        return Table.create_from_link_pairs(
            collision_link_names=["a", "b", "c"], link_name_to_sphere_index={"a": 0, "b": 1, "c": 2},
            self_collision_link_pair_ignores=ignores, self_collision_link_padding={"c": 0.01},
            all_link_spheres=spheres, link_index_to_sphere_index=torch.tensor([0, 0, 1, 2], dtype=torch.int16),
            device_cfg=DeviceCfg(device="cpu"))

    def tensors(table):
        return {f.name: getattr(table, f.name) for f in dataclasses.fields(table)
                if isinstance(getattr(table, f.name), torch.Tensor)}

    first = build(spheres)
    assert len(computed) == 1 and "collision_pairs" in tensors(first)
    again = build(spheres.clone())
    assert len(computed) == 1  # the same inputs: nothing computed
    assert all(torch.equal(value, tensors(again)[name]) for name, value in tensors(first).items())
    assert again.num_spheres == first.num_spheres
    again.collision_pairs.fill_(0)  # a copy of its own: writing to it reaches no other build
    assert all(torch.equal(value, tensors(build(spheres))[name]) for name, value in tensors(first).items())
    # Without the ignored pair the table has the pairs of links a and b too.
    assert len(build(spheres, ignores={}).collision_pairs) > len(first.collision_pairs) and len(computed) == 2
    wider = spheres.clone()
    wider[2, 3] = 0.3
    build(wider)
    assert len(computed) == 3
