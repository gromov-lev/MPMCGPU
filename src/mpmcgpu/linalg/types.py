from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

type Vector = np.ndarray[tuple[int]]
type Matrix = np.ndarray[tuple[int, int]]
type Array = np.ndarray


class ArrayModule(Protocol):
    @property
    def multiply(self) -> Callable[..., Any]: ...

    @property
    def add(self) -> Callable[..., Any]: ...

    @property
    def asarray(self) -> Callable[..., Any]: ...

    @property
    def empty(self) -> Callable[..., Any]: ...
