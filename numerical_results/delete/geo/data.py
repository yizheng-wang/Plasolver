from dataclasses import dataclass

import h5py
import numpy as np
import torch


@dataclass(frozen=True)
class TrajectoryRecord:
    trajectory_id: str
    geometry_id: str
    split: str
    path_type: str
    law_id: int
    loading_mode: str


class TrajectoryStore:
    """HDF5 reader that keeps FEM labels out of the training data path."""

    def __init__(self, path):
        self.path = str(path)
        with h5py.File(self.path, "r") as handle:
            self.loading_mode = str(handle.attrs.get("loading_mode", "displacement"))
            self.mesh = {
                key: handle["mesh"][key][...]
                for key in (
                    "coordinates",
                    "connectivity",
                    "element_dofs",
                    "gauss_b",
                    "det_j",
                    "gauss_coordinates",
                )
            }
            self.material = dict(handle["material"].attrs)
            self.records = []
            for trajectory_id, group in handle["trajectories"].items():
                self.records.append(
                    TrajectoryRecord(
                        trajectory_id,
                        str(group.attrs["geometry_id"]),
                        str(group.attrs["split"]),
                        str(group.attrs["path_type"]),
                        int(group.attrs["law_id"]),
                        str(group.attrs.get("loading_mode", self.loading_mode)),
                    )
                )
            self.geometry_ids = tuple(handle["geometries"].keys())
        self._geometry_cache = {}

    def records_for(self, split):
        return [record for record in self.records if record.split == split]

    def geometry(self, geometry_id):
        if geometry_id not in self._geometry_cache:
            with h5py.File(self.path, "r") as handle:
                group = handle["geometries"][geometry_id]
                self._geometry_cache[geometry_id] = {
                    "node_mask": group["node_mask"][...].astype(bool),
                    "element_mask": group["element_mask"][...].astype(bool),
                }
        return self._geometry_cache[geometry_id]

    def physics_batch(self, records, device):
        schedules = []
        node_masks = []
        active_node_indices = []
        element_masks = []
        with h5py.File(self.path, "r") as handle:
            for record in records:
                # Intentionally read only schedule and geometry metadata.
                group = handle["trajectories"][record.trajectory_id]
                if "load_schedule" in group:
                    schedule = group["load_schedule"][...]
                elif record.loading_mode == "force" and "force_schedule" in group:
                    schedule = group["force_schedule"][...]
                else:
                    schedule = group["displacement_schedule"][...]
                schedules.append(schedule)
                geometry = self.geometry(record.geometry_id)
                node_masks.append(geometry["node_mask"])
                active_node_indices.append(
                    np.flatnonzero(geometry["node_mask"])
                )
                element_masks.append(geometry["element_mask"])
        max_nodes = max(len(indices) for indices in active_node_indices)
        padded_indices = np.zeros(
            (len(active_node_indices), max_nodes),
            dtype=np.int64,
        )
        token_masks = np.zeros(
            (len(active_node_indices), max_nodes),
            dtype=bool,
        )
        for row, indices in enumerate(active_node_indices):
            padded_indices[row, : len(indices)] = indices
            token_masks[row, : len(indices)] = True
        return {
            "schedule": torch.as_tensor(
                np.stack(schedules), dtype=torch.float64, device=device
            ),
            "node_mask": torch.as_tensor(
                np.stack(node_masks), dtype=torch.float64, device=device
            ),
            "active_node_indices": torch.as_tensor(
                padded_indices, dtype=torch.long, device=device
            ),
            "token_mask": torch.as_tensor(
                token_masks, dtype=torch.float32, device=device
            ),
            "element_mask": torch.as_tensor(
                np.stack(element_masks), dtype=torch.float64, device=device
            ),
        }

    def supervised_batch(self, records, device):
        batch = self.physics_batch(records, device)
        fields = {
            "target_displacement": [],
            "target_plastic_strain": [],
            "target_peeq": [],
            "target_back_stress": [],
        }
        with h5py.File(self.path, "r") as handle:
            for record in records:
                group = handle["trajectories"][record.trajectory_id]
                fields["target_displacement"].append(group["displacement"][...])
                fields["target_plastic_strain"].append(group["plastic_strain"][...])
                fields["target_peeq"].append(group["peeq"][...])
                fields["target_back_stress"].append(group["back_stress"][...])
        for key, values in fields.items():
            batch[key] = torch.as_tensor(
                np.stack(values),
                dtype=torch.float64,
                device=device,
            )
        return batch

    def fem_fields(self, record):
        with h5py.File(self.path, "r") as handle:
            group = handle["trajectories"][record.trajectory_id]
            output = {
                key: group[key][...]
                for key in (
                    "displacement",
                    "stress",
                    "plastic_strain",
                    "peeq",
                    "back_stress",
                    "reaction",
                )
            }
            if "load_schedule" in group:
                output["load_schedule"] = group["load_schedule"][...]
            if "force_schedule" in group:
                output["force_schedule"] = group["force_schedule"][...]
            if "displacement_schedule" in group:
                output["displacement_schedule"] = group["displacement_schedule"][...]
            return output


def shuffled_batches(records, batch_size, rng):
    order = rng.permutation(len(records))
    for start in range(0, len(order), batch_size):
        yield [records[index] for index in order[start : start + batch_size]]

