import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

TYPES = ("vehicle", "pedestrian", "motorcyclist", "cyclist", "bus", "static",
         "background", "construction", "riderless_bicycle", "unknown")
COLUMNS = ("track_id", "focal_track_id", "object_type", "object_category", "timestep",
           "position_x", "position_y", "velocity_x", "velocity_y", "heading")


class Scenarios(torch.utils.data.Dataset):
    def __init__(self, path, limit=None, *, return_ids=False, structured_map=False, route_builder=None):
        self.path = Path(path)
        self.return_ids = return_ids
        self.structured_map = structured_map
        self.route_builder = route_builder
        self.scene_ids = []
        self.pairs = []
        pending = {}
        with self.open_archive() as file, tarfile.open(fileobj=file, mode="r:") as tar:
            for member in tar:

                tar.members.clear()
                key = Path(member.name)
                if key.suffix not in (".parquet", ".json"):
                    continue
                pair = pending.setdefault(key.parent.name, {})
                pair[key.suffix] = (member.offset_data, member.size)
                if len(pair) == 2:
                    self.pairs.append(pending.pop(key.parent.name))
                    self.scene_ids.append(key.parent.name)
                    if len(self.pairs) == limit:
                        break
        if not self.pairs or pending or (limit and len(self.pairs) < limit):
            raise ValueError(f"Incomplete scenario pairs in {path}")

    def open_archive(self):
        try:
            return self.path.open("rb")
        except FileNotFoundError:

            if self.path.suffix != ".part":
                raise
            return self.path.with_suffix("").open("rb")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        import pyarrow.parquet as pq

        def read(file, entry):
            offset, size = entry
            file.seek(offset)
            return file.read(size)

        pair = self.pairs[index]
        with self.open_archive() as file:
            table = pq.read_table(io.BytesIO(read(file, pair[".parquet"])), columns=list(COLUMNS),
                                  use_threads=False)
            lanes = json.loads(read(file, pair[".json"]))["lane_segments"]
        df = table.to_pandas()
        step = df.timestep.to_numpy()
        focal = (df.track_id == df.focal_track_id.iloc[0]).to_numpy() & (step == 49)
        xy = df[["position_x", "position_y"]].to_numpy()
        angle = df.heading.to_numpy()
        yaw = angle[focal].item()
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        origin = xy[focal]
        pos = (xy - origin) @ rot
        velocity = df[["velocity_x", "velocity_y"]].to_numpy() @ rot
        ids, idx = np.unique(df.track_id.to_numpy(), return_inverse=True)
        count = len(ids)
        track = np.zeros((count, 110, 6), dtype=np.float32)
        valid = np.zeros((count, 110), dtype=bool)
        track[idx, step] = np.column_stack((pos, velocity, np.cos(angle-yaw), np.sin(angle-yaw)))
        valid[idx, step] = True
        _, first = np.unique(idx, return_index=True)
        scored = df.object_category.to_numpy()[first] >= 2
        types = np.array([TYPES.index(v) for v in df.object_type.to_numpy()[first]])
        last = (valid[:, :50] * np.arange(50)).max(1)
        current = track[np.arange(count), last, :2]
        centers = current[scored]
        dist = ((current[:, None] - centers)**2).sum(-1).min(1)
        context = np.flatnonzero(~scored & valid[:, :50].any(1))
        order = np.r_[np.flatnonzero(scored), context[np.argsort(dist[context])[:16]]]

        lines, categories, topology = [], [], []
        for lane in lanes.values():
            points = np.array([(p["x"], p["y"]) for p in lane["centerline"]])
            if len(points) < 2:
                continue
            points = (points-origin) @ rot
            lines.append(np.column_stack((points[:-1], points[1:])))
            kind = {"VEHICLE": 0, "BIKE": 1, "BUS": 2}.get(lane["lane_type"], 3)
            categories.extend([kind] * (len(points)-1))
            if self.structured_map:
                topology.extend([lane["id"]] * (len(points)-1))
        segments = np.concatenate(lines).astype("float32") if lines else np.zeros((0, 4), np.float32)
        midpoint = (segments[:, :2] + segments[:, 2:]) / 2
        rank = np.argsort(((midpoint[:, None] - centers)**2).sum(-1).min(1))[:160]
        scene = dict(history=track[order, :50], observed=valid[order, :50], actor_type=types[order],
                     scored=scored[order], lanes=segments[rank], lane_valid=np.ones(len(rank), bool),
                     lane_type=np.array(categories, dtype=np.int64)[rank])
        if self.structured_map:

            by_id = {lane["id"]: lane for lane in lanes.values()}
            selected = np.asarray(topology)[rank]
            geometry = np.zeros((len(selected), 15), np.float32)
            for lane_id in np.unique(selected):
                lane = by_id[lane_id]
                rows = np.flatnonzero(selected == lane_id)
                for i, neighbors in enumerate((lane["predecessors"], lane["successors"],
                                               [lane["left_neighbor_id"]], [lane["right_neighbor_id"]])):
                    points = []
                    for neighbor in neighbors:
                        if neighbor in by_id and by_id[neighbor]["centerline"]:
                            line = by_id[neighbor]["centerline"]
                            p = line[-1 if i==0 else 0 if i==1 else len(line)//2]
                            points.append([p["x"],p["y"]])
                    if points:
                        ref = (np.mean(points, axis=0)-origin) @ rot
                        geometry[rows, 3*i:3*i+2] = (ref-midpoint[rank[rows]])/10
                        geometry[rows, 3*i+2] = 1.
                geometry[rows,12] = lane["is_intersection"]
                for side, key in enumerate(("left_lane_boundary","right_lane_boundary")):
                    boundary = lane[key]
                    if boundary:
                        pts = (np.asarray([(p["x"],p["y"]) for p in boundary])-origin) @ rot
                        d = pts[None] - midpoint[rank[rows],None]
                        geometry[rows,13+side] = np.sqrt((d*d).sum(-1).min(-1))/10
            scene["map_geometry"] = geometry
        if self.route_builder is not None:
            scene.update(self.route_builder(lanes, origin, rot, scene))
        sample = ({k: torch.from_numpy(v) for k, v in scene.items()},
                  torch.from_numpy(track[order, 50:, :2]), torch.from_numpy(valid[order, 50:]))
        if self.return_ids:
            return sample, (self.scene_ids[index], ids[order].tolist())
        return sample


def collate(items):
    scenes, targets, masks = zip(*items)
    return ({k: pad_sequence([s[k] for s in scenes], batch_first=True) for k in scenes[0]},
            pad_sequence(targets, batch_first=True), pad_sequence(masks, batch_first=True))
