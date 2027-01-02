from collections.abc import Mapping
from datetime import datetime
from enum import Enum, auto
from typing import Annotated, Any, Literal, NewType, TypeIs, get_args

import numpy as np
import pandas as pd
import pydantic

type DatetimeLike = pd.Timestamp | np.datetime64 | datetime | str
type Timestamp = Annotated[
    pd.Timestamp,
    pydantic.PlainValidator(pd.Timestamp),
]
type Timedelta = Annotated[
    pd.Timedelta,
    pydantic.PlainValidator(pd.Timedelta),
]
type ArrayFloat32 = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
type ArrayInt16 = np.ndarray[tuple[int, ...], np.dtype[np.int16]]
type ArrayND[D: np.generic] = np.ndarray[tuple[int, ...], np.dtype[D]]
type Array1D[D: np.generic] = np.ndarray[tuple[int], np.dtype[D]]
type Array2D[D: np.generic] = np.ndarray[tuple[int, int], np.dtype[D]]

# A numcodecs/zarr codec serialized to its config dict (Codec.to_dict()); an
# Encoding filter, compressor, or serializer.
type CodecConfig = dict[str, Any]

type TimestampUnits = Literal["seconds"]
type TimedeltaUnits = Literal["seconds since 1970-01-01 00:00:00"]


type Dim = Literal[
    # Temporal
    "time",
    "init_time",
    "lead_time",
    # Ensemble
    "ensemble_member",
    "statistic",
    # Spatial
    "latitude",
    "longitude",
    "x",
    "y",
    "cell",
    # Climatology
    "day_of_year",
    "hour",
    # Vertical (a vertical group's name equals its dimension name, see VerticalGroup).
    "pressure_level",
    "model_level",
    "height_above_mean_sea_level",
    "depth_below_ground",
]
type AppendDim = Literal["init_time", "time", "day_of_year"]
assert set(get_args(AppendDim.__value__)) <= set(get_args(Dim.__value__))


class RootGroup(Enum):
    ROOT = auto()  # pure sentinel; the root zarr group has no name


ROOT = RootGroup.ROOT

# A variable on a dense, comparable vertical dimension lives in a zarr group named
# after that dimension (group name == dimension name). Expand as new types are added.
type VerticalGroup = Literal[
    "pressure_level", "model_level", "height_above_mean_sea_level", "depth_below_ground"
]
# A baseline period named by its first and last years, e.g. "2000-2019".
# A baseline group adds no dimension to the root's dims.
BaselineGroup = NewType("BaselineGroup", str)
# A variable's group: ROOT (single-level, lives at the dataset root), a vertical group
# or a baseline group.
type Group = (
    VerticalGroup
    | Annotated[BaselineGroup, pydantic.StringConstraints(pattern=r"^\d{4}-\d{4}$")]
    | RootGroup
)
_VERTICAL_GROUPS = frozenset(get_args(VerticalGroup.__value__))
assert set(get_args(Dim.__value__)) >= _VERTICAL_GROUPS


def is_vertical_group(group: object) -> TypeIs[VerticalGroup]:
    return group in _VERTICAL_GROUPS


# Each group's dims, as declared by a TemplateConfig subclass.
type Dims = Mapping[Group, tuple[Dim, ...]]
