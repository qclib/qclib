# Copyright 2021 qclib project.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
See the test `test.test_frqi`.

The `FrqiInitialize` initialization is linked to `Ucr`
because it is a direct application of the latter.
Therefore, the test `test.gates.test_ucr` would be a
duplicate of it. Only the validation of the angles is tested here.
"""

from unittest import TestCase
from math import nan, pi
from qiskit.circuit.library import RYGate, RZGate
from qclib.gates.ucr import Ucr


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring

class TestUcr(TestCase):
    def test_invalid_angles(self):
        for r_gate, limit in ((RYGate, pi), (RZGate, 2*pi)):
            for angles in ([-0.1, 1.0], [1.0, limit + 0.1], [0.0, nan]):
                with self.assertRaises(ValueError):
                    Ucr(angles, r_gate=r_gate)

            Ucr([0.0, limit], r_gate=r_gate)
