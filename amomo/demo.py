"""Run AMoMo on the packaged examples and explore the predictions in a viser 3D viewer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import viser

from amomo.checkpoints import default_model_root
from amomo.inference import add_checkpoint_arguments, predict, prediction_model
from amomo.inputs import ObservationEncoder, read_observation
from amomo.visualize import add_scene, draw_overlay, load_rgb_and_depth_m

EXAMPLE_ROOT = Path(__file__).resolve().parent.parent / "example"
EXAMPLES = {
    "mug-green": dict(
        scene="tabletop",
        instruction="Put the white mug in the green bowl.",
        intrinsics=[0.6666666666666666, 1.1851851851851851, 0.5, 0.5],
        contact_uv=None,
    ),
    "drawer": dict(
        scene="drawer",
        instruction="Slide the drawer straight out.",
        intrinsics=[0.8333333333333334, 1.1111111111111112, 0.5, 0.5],
        contact_uv=[0.5005208333333333, 0.5006944444444444],
    ),
    "laptop": dict(
        scene="laptop",
        instruction="Open the laptop fully.",
        intrinsics=[0.4166666666666667, 0.7407407407407407, 0.5, 0.5],
        contact_uv=[0.5005208333333333, 0.5731481481481482],
    ),
}


def inputs(name):
    folder = EXAMPLE_ROOT / EXAMPLES[name]["scene"]
    return folder / "rgb.png", folder / "depth_m.npy"


def run_examples(args):
    encoder = ObservationEncoder(args.model_root, "cuda", cpu_offload=args.cpu_offload)
    observations = {}
    for name, spec in EXAMPLES.items():
        rgb, item = read_observation(*inputs(name), "m", spec["intrinsics"])
        item.update(encoder.encode(rgb, spec["instruction"]))
        observations[name] = item
    del encoder
    torch.cuda.empty_cache()
    model = prediction_model(args)

    results = {}
    for name, spec in EXAMPLES.items():
        result = predict(
            model,
            observations[name],
            sample_id=name,
            contact_uv=spec["contact_uv"],
            seed=args.seed,
        )
        out = args.output_dir / name
        out.mkdir(parents=True, exist_ok=True)
        record = dict(result, instruction=spec["instruction"], contact_uv=spec["contact_uv"])
        (out / "trajectory.json").write_text(json.dumps(record, indent=2) + "\n")
        results[name] = result
        xyz = np.asarray(result["xyz_camera_m"])
        print(f"\n[{name}] {spec['instruction']}")
        print(f"  start (m): {np.round(xyz[0], 3).tolist()}")
        print(f"  end   (m): {np.round(xyz[-1], 3).tolist()}")
    del model
    torch.cuda.empty_cache()
    return results


def describe(name, result):
    spec = EXAMPLES[name]
    xyz = np.asarray(result["xyz_camera_m"])
    length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum() * 100
    mode = "given 2D contact point" if spec["contact_uv"] else "contact and motion predicted"
    start, end = (", ".join(f"{v:.2f}" for v in xyz[i]) for i in (0, -1))
    return (
        f"**Instruction:** {spec['instruction']}\n\n"
        f"**Mode:** {mode}\n\n"
        f"**Path length:** {length:.1f} cm\n\n"
        f"**Start:** ({start}) m  \n**End:** ({end}) m"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--model-root", type=Path, default=default_model_root())
    add_checkpoint_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False

    server = viser.ViserServer(host=args.host, port=args.port, label="AMoMo")
    server.scene.set_up_direction("-y")
    status = server.gui.add_markdown("Running AMoMo on the examples...")
    results = run_examples(args)
    status.remove()

    scenes = {}
    for name, spec in EXAMPLES.items():
        rgb, depth_m = load_rgb_and_depth_m(*inputs(name), "m")
        handles, extent = add_scene(
            server, name, rgb, depth_m, spec["intrinsics"], results[name]
        )
        handles["root"].visible = False
        overlay = draw_overlay(rgb, results[name]["uv_normalized"], contact_uv=spec["contact_uv"])
        scenes[name] = dict(handles=handles, extent=extent, overlay=overlay)

    server.gui.add_markdown("## AMoMo\nThe future as a query for world motion models.")
    example = server.gui.add_dropdown("Example", list(EXAMPLES), initial_value="mug-green")
    info = server.gui.add_markdown("")
    image = server.gui.add_image(scenes["mug-green"]["overlay"], format="jpeg")
    with server.gui.add_folder("Display"):
        point_size = server.gui.add_slider("Point size", 0.25, 3.0, 0.05, 1.0)
        show_camera = server.gui.add_checkbox("Input camera", True)

    def set_view(client, name):
        xyz = np.asarray(results[name]["xyz_camera_m"])
        target = xyz.mean(axis=0)
        distance = float(np.linalg.norm(target))
        with client.atomic():
            client.camera.up_direction = (0.0, -1.0, 0.0)
            client.camera.position = tuple(target + np.array([-0.3, -0.25, -0.8]) * distance)
            client.camera.look_at = tuple(target)

    def show(name):
        for key, scene in scenes.items():
            scene["handles"]["root"].visible = key == name
        info.content = describe(name, results[name])
        image.image = scenes[name]["overlay"]
        for client in server.get_clients().values():
            set_view(client, name)

    @example.on_update
    def _(_):
        show(example.value)

    @point_size.on_update
    def _(_):
        for scene in scenes.values():
            scene["handles"]["cloud"].point_size = scene["handles"]["point_size"] * point_size.value

    @show_camera.on_update
    def _(_):
        for scene in scenes.values():
            scene["handles"]["camera"].visible = show_camera.value

    server.on_client_connect(lambda client: set_view(client, example.value))
    show(example.value)
    server.sleep_forever()


if __name__ == "__main__":
    main()
