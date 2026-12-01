from dataclasses import dataclass

import h5py
import numpy as np
import torch

MATERIAL_FIELD_KEYS = (
    "young",
    "poisson",
    "isotropic_hardening",
    "kinematic_hardening",
)


def _decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _material_attr_value(key, value):
    value = _decode_attr(value)
    if key == "hardening_model":
        return str(value)
    if key == "return_mapping_iterations":
        return int(value)
    return float(value)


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
            self.material = {
                key: _material_attr_value(key, value)
                for key, value in dict(handle["material"].attrs).items()
            }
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
        self._n_elements = len(self.mesh["connectivity"])
        self._n_gauss = self.mesh["gauss_b"].shape[1]

    def records_for(self, split):
        return [record for record in self.records if record.split == split]

    def _homogeneous_material_fields(self):
        fields = {
            key: np.full(
                (self._n_elements, self._n_gauss),
                float(self.material[key]),
                dtype=np.float64,
            )
            for key in MATERIAL_FIELD_KEYS
        }
        fields["yield_stress"] = float(self.material["yield_stress"])
        return fields

    def _load_geometry_material(self, group):
        if "material" not in group:
            return self._homogeneous_material_fields()
        material_group = group["material"]
        fields = {}
        for key in MATERIAL_FIELD_KEYS:
            if key in material_group:
                fields[key] = material_group[key][...]
            else:
                fields[key] = np.full(
                    (self._n_elements, self._n_gauss),
                    float(self.material[key]),
                    dtype=np.float64,
                )
        if "yield_stress" in material_group.attrs:
            fields["yield_stress"] = float(material_group.attrs["yield_stress"])
        else:
            fields["yield_stress"] = float(self.material["yield_stress"])
        return fields

    def geometry(self, geometry_id):
        if geometry_id not in self._geometry_cache:
            with h5py.File(self.path, "r") as handle:
                group = handle["geometries"][geometry_id]
                self._geometry_cache[geometry_id] = {
                    "node_mask": group["node_mask"][...].astype(bool),
                    "element_mask": group["element_mask"][...].astype(bool),
                    "material": self._load_geometry_material(group),
                }
        return self._geometry_cache[geometry_id]

    def physics_batch(self, records, device):
        schedules = []
        node_masks = []
        active_node_indices = []
        element_masks = []
        material_fields = {key: [] for key in MATERIAL_FIELD_KEYS}
        yield_stresses = []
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
                material = geometry["material"]
                for key in MATERIAL_FIELD_KEYS:
                    material_fields[key].append(material[key])
                yield_stresses.append(material["yield_stress"])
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
        batch = {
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
            "material_yield_stress": torch.as_tensor(
                np.asarray(yield_stresses, dtype=np.float64),
                dtype=torch.float64,
                device=device,
            ),
        }
        for key in MATERIAL_FIELD_KEYS:
            batch["material_{}".format(key)] = torch.as_tensor(
                np.stack(material_fields[key]),
                dtype=torch.float64,
                device=device,
            )
        batch["hardening_model"] = str(
            self.material.get("hardening_model", "nonlinear")
        )
        batch["saturation_rate"] = float(
            self.material.get("saturation_rate", 1.0)
        )
        batch["return_mapping_iterations"] = int(
            self.material.get("return_mapping_iterations", 20)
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
